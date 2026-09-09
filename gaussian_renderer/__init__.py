#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import torch
import math
from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer

from scene.gaussian_model import GaussianModel
from utils.sh_utils import eval_sh
from utils.rigid_utils import from_homogenous, to_homogenous


_BG_PRESETS = {"black": 0.0, "gray": 0.5, "white": 1.0}


def get_background(dataset, device="cuda"):
    """Resolve the background color tensor from dataset params.

    dataset.background accepts "black" / "gray" / "white" or a numeric gray
    level in [0, 1] (e.g. 0.5). Falls back to the legacy white_background flag
    when background is not set (older cfg_args / saved configs)."""
    value = getattr(dataset, "background", None)
    if value is None or value == "":
        value = "white" if getattr(dataset, "white_background", False) else "black"
    gray = _BG_PRESETS.get(str(value).lower())
    if gray is None:
        gray = float(value) # arbitrary gray level, e.g. background: 0.3
    return torch.tensor([gray, gray, gray], dtype=torch.float32, device=device)


def render(viewpoint_camera, pc: GaussianModel, pipe, bg_color: torch.Tensor, d_xyz, d_rotation, d_scaling, is_6dof=False,
           scaling_modifier=1.0, override_color=None, mask=None): # mask must has same shape[0] with pc.get_xyz
    """
    Render the scene with diff_gaussian_rasterization.
    Background tensor (bg_color) must be on GPU!
    """

    # Create zero tensor. We will use it to make pytorch return gradients of the 2D (screen-space) means
    screenspace_points = torch.zeros_like(pc.get_xyz, dtype=pc.get_xyz.dtype, requires_grad=True, device="cuda") + 0
    screenspace_points_densify = torch.zeros_like(pc.get_xyz, dtype=pc.get_xyz.dtype, requires_grad=True, device="cuda") + 0
    try:
        screenspace_points.retain_grad()
        screenspace_points_densify.retain_grad()
    except:
        pass

    # Set up rasterization configuration
    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)

    raster_settings = GaussianRasterizationSettings(
        image_height=int(viewpoint_camera.image_height),
        image_width=int(viewpoint_camera.image_width),
        tanfovx=tanfovx,
        tanfovy=tanfovy,
        bg=bg_color,
        scale_modifier=scaling_modifier,
        viewmatrix=viewpoint_camera.world_view_transform,
        projmatrix=viewpoint_camera.full_proj_transform,
        sh_degree=pc.active_sh_degree,
        campos=viewpoint_camera.camera_center,
        prefiltered=False,
        debug=pipe.debug,
    )

    rasterizer = GaussianRasterizer(raster_settings=raster_settings)

    if is_6dof:
        if torch.is_tensor(d_xyz) is False:
            means3D = pc.get_xyz
        else:
            means3D = from_homogenous(
                torch.bmm(d_xyz, to_homogenous(pc.get_xyz).unsqueeze(-1)).squeeze(-1))
    else:
        means3D = pc.get_xyz + d_xyz
    
    opacity = pc.get_opacity
    if mask is not None:
        opacity = opacity.clone()
        opacity[mask] = torch.tensor(0.0, device=opacity.device)
    # If precomputed 3d covariance is provided, use it. If not, then it will be computed from
    # scaling / rotation by the rasterizer.
    scales = None
    rotations = None
    cov3D_precomp = None
    if pipe.compute_cov3D_python:
        cov3D_precomp = pc.get_covariance(scaling_modifier)
    else:
        # bound the deformed scale to [0, 2x] the static scale: an unbounded d_scaling
        # grows until the splat covers the whole image (tile-intersection table OOM)
        if torch.is_tensor(d_scaling):
            d_scaling = torch.clamp(d_scaling, -pc.get_scaling, pc.get_scaling)
        scales = pc.get_scaling + d_scaling
        rotations = pc.get_rotation + d_rotation

    # If precomputed colors are provided, use them. Otherwise, if it is desired to precompute colors
    # from SHs in Python, do it. If not, then SH -> RGB conversion will be done by rasterizer.
    shs = None
    colors_precomp = None
    if colors_precomp is None:
        if pipe.convert_SHs_python:
            shs_view = pc.get_features.transpose(1, 2).view(-1, 3, (pc.max_sh_degree + 1) ** 2)
            dir_pp = (pc.get_xyz - viewpoint_camera.camera_center.repeat(pc.get_features.shape[0], 1))
            dir_pp_normalized = dir_pp / dir_pp.norm(dim=1, keepdim=True)
            sh2rgb = eval_sh(pc.active_sh_degree, shs_view, dir_pp_normalized)
            colors_precomp = torch.clamp_min(sh2rgb + 0.5, 0.0)
        else:
            shs = pc.get_features
    else:
        colors_precomp = override_color

    # Rasterize visible Gaussians to image, obtain their radii (on screen).
    # ashawkey renderer: depth & alpha are both differentiable (forward+backward);
    # depth is premultiplied (sum w_i * d_i, no background term), so pixels without
    # gaussian coverage report ~0 -> use "alpha" to mask them in depth losses.
    rendered_image, radii, depth, alpha = rasterizer(
        means3D=means3D,
        means2D=screenspace_points,
        shs=shs,
        colors_precomp=colors_precomp,
        opacities=opacity,
        scales=scales,
        rotations=rotations,
        cov3D_precomp=cov3D_precomp)

    # Those Gaussians that were frustum culled or had a radius of 0 were not visible.
    # They will be excluded from value updates used in the splitting criteria.
    # NOTE: the old fork had a separate means2D_densify gradient path; the ashawkey
    # renderer has a single means2D channel. Densification only reads
    # "viewspace_points" (train.py), so the densify tensor is kept as a key for
    # compatibility but carries no gradient.
    return {"render": rendered_image,
            "viewspace_points": screenspace_points,
            "viewspace_points_densify": screenspace_points_densify,
            "visibility_filter": radii > 0,
            "radii": radii,
            "depth": depth,
            "alpha": alpha}


def _deformed_means(pc, d_xyz, is_6dof):
    # same means construction as render: warm-up iterations pass d_xyz=0.0
    if is_6dof:
        if torch.is_tensor(d_xyz) is False:
            return pc.get_xyz
        return from_homogenous(
            torch.bmm(d_xyz, to_homogenous(pc.get_xyz).unsqueeze(-1)).squeeze(-1))
    return pc.get_xyz + d_xyz


def _viewmat_K(viewpoint_camera):
    """OpenCV w2c (4x4) and 3x3 K for gsplat's rasterization.

    world_view_transform stores the w2c [R^T | T] transposed (3DGS convention,
    cf. graphics_utils.getWorld2View2 and depth_utils._w2c_from_cam); GUI MiniCams
    lack .intrinsic, so K is rebuilt from the FoV then (same construction as
    graphics_utils.getIntrinsicMatrix)."""
    viewmat = viewpoint_camera.world_view_transform.transpose(0, 1).float().contiguous()
    if getattr(viewpoint_camera, "intrinsic", None) is not None:
        K = viewpoint_camera.intrinsic[:3, :3].float().contiguous()
    else:
        W, H = int(viewpoint_camera.image_width), int(viewpoint_camera.image_height)
        fx = W / (2.0 * math.tan(viewpoint_camera.FoVx * 0.5))
        fy = H / (2.0 * math.tan(viewpoint_camera.FoVy * 0.5))
        K = torch.tensor([[fx, 0.0, W / 2.0], [0.0, fy, H / 2.0], [0.0, 0.0, 1.0]],
                         device=viewmat.device, dtype=viewmat.dtype)
    return viewmat, K


_pixel_grid_cache = {}


def _pixel_grid(height, width, device):
    key = (height, width, str(device))
    grid = _pixel_grid_cache.get(key)
    if grid is None:
        ys, xs = torch.meshgrid(
            torch.arange(height, device=device, dtype=torch.float32),
            torch.arange(width, device=device, dtype=torch.float32),
            indexing="ij")
        grid = torch.stack([xs, ys], dim=-1) # (H, W, 2) (x, y)
        _pixel_grid_cache[key] = grid
    return grid


def render_scene_flow(viewpoint_camera, pc: GaussianModel,
                      d_xyz_cur, d_rotation_cur, d_scaling_cur,
                      d_xyz_tgt, cam_tgt, is_6dof=False):
    """Center-displacement optical flow between the current camera's frame and
    cam_tgt's frame (ref: mono_4dgs/src/seg_modules/flow_supervision.py).

    1. means(t_cur)  -> rasterization GEOMETRY (decides which pixels are covered)
    2. means(t_tgt)  -> rasterization "colour" (per-Gaussian target 3D position)
    3. alpha-blend   -> per-pixel expected target-frame 3D world position
    4. project that position into cam_tgt (K, w2c)
    5. subtract the pixel grid -> forward flow (H, W, 2), covering BOTH camera
       and object motion exactly (replaces the motion-gs conic approximation
       plus the separate camera-flow / warp decomposition).

    Returns (flow [H, W, 2] carrying autograd, valid [H, W] bool, alpha [H, W])."""
    from gsplat.rendering import rasterization

    means_cur = _deformed_means(pc, d_xyz_cur, is_6dof)
    means_tgt = _deformed_means(pc, d_xyz_tgt, is_6dof)
    # same bound as render(): deformed scale within [0, 2x] static, or oversized splats
    # blow up the gsplat intersection buffers just like in the dgr path
    if torch.is_tensor(d_scaling_cur):
        d_scaling_cur = torch.clamp(d_scaling_cur, -pc.get_scaling, pc.get_scaling)

    viewmat, K = _viewmat_K(viewpoint_camera)
    renders, alphas, _ = rasterization(
        means=means_cur,
        quats=pc.get_rotation + d_rotation_cur,
        scales=pc.get_scaling + d_scaling_cur,
        opacities=pc.get_opacity.flatten(),
        colors=means_tgt, # (N, 3) -> per-pixel blended target world position
        viewmats=viewmat[None],
        Ks=K[None],
        width=int(viewpoint_camera.image_width),
        height=int(viewpoint_camera.image_height),
        sh_degree=None,
        near_plane=0.01,
        far_plane=1e10,
        packed=False,
        rasterize_mode="classic",
        render_mode="RGB",
    )
    blended_xyz = renders[0] # (H, W, 3) = sum_i w_i * X_tgt_i (premultiplied)
    alpha = alphas[0, ..., 0] # (H, W) = sum_i w_i
    expected_xyz = blended_xyz / alpha.clamp(min=1e-4).unsqueeze(-1)

    viewmat_t, K_t = _viewmat_K(cam_tgt)
    cam_pts = expected_xyz @ viewmat_t[:3, :3].T + viewmat_t[:3, 3]
    z = cam_pts[..., 2]
    z_safe = z.clamp(min=1e-6)
    u = cam_pts[..., 0] * K_t[0, 0] / z_safe + K_t[0, 2]
    v = cam_pts[..., 1] * K_t[1, 1] / z_safe + K_t[1, 2]
    uv_tgt = torch.stack([u, v], dim=-1)

    height, width = alpha.shape
    flow = uv_tgt - _pixel_grid(height, width, alpha.device)
    # isfinite: NaN gaussians (degenerate scales/covariances) splat garbage blobs;
    # NaN comparisons are False, so those pixels drop out of valid automatically
    valid = (alpha > 0.5) & (z > 0.01) & torch.isfinite(flow).all(-1)
    return flow, valid, alpha
