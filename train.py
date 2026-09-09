import os
import torch

from utils.loss_utils import l1_loss, ssim
from gaussian_renderer import render, network_gui, render_scene_flow, get_background
import sys
from scene import Scene, GaussianModel, DeformModel
from utils.general_utils import safe_state, get_linear_noise_func
import uuid
from tqdm import tqdm
from utils.image_utils import rgb2gray
from argparse import ArgumentParser, Namespace
from collections import deque
from arguments import ModelParams, PipelineParams, OptimizationParams, apply_yaml_config

from utils.depth_utils import DepthEstimator
from loss_event import EventLoss
from utils.bspline_utils import get_viewcams_from_spline
import numpy as np
from utils.mask_utils import get_event_list
from utils.sample_utils import adaptive_sample, generate_paris
from utils.flow_utils import calculate_camera_flow

try:
    from torch.utils.tensorboard import SummaryWriter

    TENSORBOARD_FOUND = True
except ImportError:
    TENSORBOARD_FOUND = False


def training(dataset, opt, pipe, testing_iterations, saving_iterations, args):
    device = dataset.data_device#torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    tb_writer = prepare_output_and_logger(dataset)
    gaussians = GaussianModel(dataset.sh_degree)
    deform = DeformModel(dataset.is_blender, dataset.is_6dof)
    deform.train_setting(opt)

    scene = Scene(dataset, gaussians, shuffle=False)
    gaussians.training_setup(opt)

    background = get_background(dataset, device)

    iter_start = torch.cuda.Event(enable_timing=True)
    iter_end = torch.cuda.Event(enable_timing=True)
    # per-branch CUDA timers: record() is async (no sync); values are only read (and thus
    # synchronized) at the [TIMER] print every 100 iterations, post-warm_up
    branch_ev = {name: (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                 for name in ("deform", "contrast", "motion", "backward")}

    viewpoint_stack = None
    ema_loss_for_log = 0.0
    best_ssim = 0.0
    best_iteration = 0
    progress_bar = tqdm(range(opt.iterations), desc="Training progress")
    smooth_term = get_linear_noise_func(lr_init=0.1, lr_final=1e-15, lr_delay_mult=0.01, max_steps=20000) # for 
    
    # new added part
    event_loss = EventLoss(device=device)
    depth_estimator = DepthEstimator(backend=opt.depth_backend)
    events_threshold_negpos = torch.tensor([opt.C_neg, opt.C_pos], dtype=torch.float32, device=device)
    all_events = scene.all_events # [N, 4] t,x,y,pol t increase
    # convert events once here: replaces per-iter numpy->cuda blocking copy with a zero-copy slice
    all_events_t = torch.from_numpy(np.ascontiguousarray(scene.all_events)).float()
    if all_events_t.numel() * all_events_t.element_size() < 2 * 1024**3:  # < 2GB: keep resident on GPU
        all_events_t = all_events_t.to(device)
    else:  # too large: pinned CPU, async H2D per slice
        all_events_t = all_events_t.pin_memory()

    # spline part
    Rspline = scene.Rspline
    Tspline = scene.Tspline
    cam_intri = scene.cam_intri
    # mask for real world event
    rectify_mask = scene.rectify_mask
    if rectify_mask is not None:
        rectify_mask = torch.from_numpy(rectify_mask).to(device)
        # crop mask to render resolution once here (real world only),
        # E from event_loss is [1, H, W] with H=cam_intri[3], W=cam_intri[2]
        rectify_mask = rectify_mask[:cam_intri[3], :cam_intri[2]]
    # get K here
    if isinstance(scene.K, torch.Tensor):
        K = scene.K.to(device)
    else:
        K = torch.from_numpy(scene.K).to(device)
    if scene.scale is not None:
        scale = scene.scale
    else:
        scale = 1.0

    i = 0
    pairs = None
    # render cache for the pose-conditioned depth loss: (event timestamp in ns, render)
    # of the latest iterations; poses are re-evaluated from the timestamps via the spline
    render_history = deque(maxlen=opt.depth_history_maxlen)
    for iteration in range(1, opt.iterations + 1):
        if network_gui.conn == None:
            network_gui.try_connect()
        while network_gui.conn != None:
            try:
                net_image_bytes = None
                custom_cam, do_training, pipe.do_shs_python, pipe.do_cov_python, keep_alive, scaling_modifer = network_gui.receive()
                if custom_cam != None:
                    net_image = render(custom_cam, gaussians, pipe, background, scaling_modifer)["render"]
                    net_image_bytes = memoryview((torch.clamp(net_image, min=0, max=1.0) * 255).byte().permute(1, 2, 0).contiguous().cpu().numpy())
                network_gui.send(net_image_bytes, dataset.source_path)
                if do_training and ((iteration < int(opt.iterations)) or not keep_alive):
                    break
            except Exception as e:
                network_gui.conn = None

        iter_start.record()

        # Every 1000 its we increase the levels of SH up to a maximum degree (max is 3 now)
        if iteration % 1000 == 0:
            gaussians.oneupSHdegree()

        # Pick a random Camera
        if not viewpoint_stack or i >= len(pairs)-1:
            viewpoint_stack = scene.getTrainCameras().copy() 
            if not opt.use_spline:
                pairs = generate_paris(200, opt.interval_range, len(viewpoint_stack), keep_uni = False)
            else:
                # Linearly decay time_scale from 1 to 0.1 over the course of training iterations
                time_scale = 1.0 - iteration / float(opt.iterations)
                time_scale = max(time_scale, 0.3)
                time_interval_new =  (int(time_scale * opt.interval_time[0]), int(time_scale * opt.interval_time[1]))
                pairs = adaptive_sample(200, opt.interval_time, opt.interval_range_spline, all_events[:,0])  
            num_frame = len(pairs)
            i = 0

        total_frame = num_frame - i 
        time_interval = 1 / total_frame
        
        if not opt.use_spline:
            # get viewpoint cam from different interval
            viewpoint_cam = viewpoint_stack[pairs[i][0] + pairs[i][1]]
            viewpoint_cam_before = viewpoint_stack[pairs[i][0]]
            event_index = viewpoint_cam.closest_event_index 
            event_index_before = viewpoint_cam_before.closest_event_index 
        else:
            event_index = pairs[i][0] + pairs[i][1]
            event_index_before = pairs[i][0]
            timestamp = all_events[event_index, 0]
            timestamp_before = all_events[event_index_before, 0]
            view_cams = get_viewcams_from_spline([timestamp, timestamp_before], Rspline, Tspline, cam_intri, device=device)
            viewpoint_cam, viewpoint_cam_before = view_cams[0], view_cams[1]
        i = i+1

        if dataset.load2gpu_on_the_fly:
            viewpoint_cam.load2device()
            viewpoint_cam_before.load2device()
        fid = viewpoint_cam.fid
        fid_before = viewpoint_cam_before.fid

        if iteration < opt.warm_up:
            d_xyz, d_rotation, d_scaling = 0.0, 0.0, 0.0
            d_xyz_before, d_rotation_before, d_scaling_before = 0.0, 0.0, 0.0
        else:
            N = gaussians.get_xyz.shape[0]
            time_input = fid.unsqueeze(0).expand(N, -1)
            time_input_before = fid_before.unsqueeze(0).expand(N, -1)
            ast_noise = 0 if dataset.is_blender else torch.randn(1, 1, device=device).expand(N, -1) * time_interval * smooth_term(iteration)
            branch_ev["deform"][0].record()
            d_xyz, d_rotation, d_scaling = deform.step(gaussians.get_xyz.detach(), time_input + ast_noise)
            d_xyz_before, d_rotation_before, d_scaling_before = deform.step(gaussians.get_xyz.detach(), time_input_before + ast_noise)
            branch_ev["deform"][1].record()
            # real-world dynamic scenes: scale down deform outputs to match scene scale
            if not dataset.is_blender:
                d_xyz, d_rotation, d_scaling = 0.05 * d_xyz, 0.05 * d_rotation, 0.05 * d_scaling
                d_xyz_before, d_rotation_before, d_scaling_before = 0.05 * d_xyz_before, 0.05 * d_rotation_before, 0.05 * d_scaling_before
        
        # Render
        render_pkg_re_before = render(viewpoint_cam_before, gaussians, pipe, background, 
                                      d_xyz_before, d_rotation_before, d_scaling_before, dataset.is_6dof)
        image_before = render_pkg_re_before["render"]
        depth_before = render_pkg_re_before["depth"]
        alpha_before = render_pkg_re_before["alpha"] # per-pixel gaussian coverage

        render_pkg_re = render(viewpoint_cam, gaussians, pipe, background, 
                               d_xyz, d_rotation, d_scaling, dataset.is_6dof)
        image, viewspace_point_tensor, visibility_filter, radii = render_pkg_re["render"], render_pkg_re[
            "viewspace_points"], render_pkg_re["visibility_filter"], render_pkg_re["radii"]
        depth = render_pkg_re["depth"]
        alpha = render_pkg_re["alpha"] # per-pixel gaussian coverage

        if dataset.is_color is False:
            image = image[0, :, :].unsqueeze(0)
            image_before = image_before[0, :, :].unsqueeze(0)

        events = all_events_t[event_index_before:event_index]
        if events.device != image.device:
            events = events.to(image.device, non_blocking=True)

        E, E_hat, event_mask, esi_maps_tuple = event_loss.event_component(events, image, image_before, events_threshold_negpos)

        num_events = events.shape[0]

        min_e = E.min() 
        max_e = E.max()
        E_normalized = (E - min_e) / (max_e - min_e)
        E_hat_normalized = (E_hat - min_e) / (max_e - min_e)

        event_warp_loss = torch.tensor(0.0, device=events.device)
        event_flow_loss = torch.tensor(0.0, device=events.device)
        event_spatial_loss = torch.tensor(0.0, device=events.device)
        event_textureless_loss = torch.tensor(0.0, device=events.device)
        event_depth_loss = torch.tensor(0.0, device=events.device)
        event_motion_loss = torch.tensor(0.0, device=events.device)

        if opt.use_contrast and iteration > 10000:# > opt.warm_up and iteration < 10000:

            branch_ev["contrast"][0].record()
            timestamp_wp = np.array([timestamp_before + opt.warp_time * i for i in range(opt.warp_batch+1)])
            view_cameras = get_viewcams_from_spline(timestamp_wp, Rspline, Tspline, cam_intri, device=device)

            event_list = get_event_list(events, timestamp_wp, dynamic_mask=None) # where dynamic object removed
            event_tmp = torch.cat(event_list, dim=0) # event_list[0]

            # Gaussian centres at the END of the event interval (the flow "colour")
            N = gaussians.get_xyz.shape[0]
            time_input_tmp = view_cameras[-1].fid.unsqueeze(0).expand(N, -1)
            d_xyz_2, d_rotation_2, d_scaling_2 = deform.step(gaussians.get_xyz.detach(), time_input_tmp + ast_noise)
            if not dataset.is_blender:
                d_xyz_2, d_rotation_2, d_scaling_2 = 0.05 * d_xyz_2, 0.05 * d_rotation_2, 0.05 * d_scaling_2

            # center-displacement scene flow (ref: mono_4dgs flow_supervision.py): exact
            # forward flow (camera + object motion) replacing conic gs_flow + warp decomposition.
            scene_flow, flow_valid, flow_alpha = render_scene_flow(
                viewpoint_cam_before, gaussians,
                d_xyz_before, d_rotation_before, d_scaling_before,
                d_xyz_2, view_cameras[-1], dataset.is_6dof)
            # camera-only flow as fallback where the scene flow is invalid;
            # gradient reaches deform ONLY via the scene flow (poses fixed by spline) -> detach
            camera_flow = calculate_camera_flow(depth_before.detach(), viewpoint_cam_before, view_cameras[-1])
            # dgr depth is premultiplied (no /alpha): low-coverage pixels report tiny depth
            # and explode through 1/z -> gate the camera-flow fallback by rasterized coverage.
            fallback_ok = (flow_alpha > 0.9) & (depth_before.detach() > 1e-6)
            camera_flow = camera_flow * fallback_ok # (2,H,W) * (1,H,W)
            optical_flow = torch.where(flow_valid.unsqueeze(-1), scene_flow,
                                        camera_flow.detach().permute(1, 2, 0))
            
            # image gradients detached: supervise motion (flow), not image structure
            event_flow_loss = event_loss.event_flow_loss(image_before.detach(), event_tmp, optical_flow, rectify_mask)
            branch_ev["contrast"][1].record()

        batch_test = None
        if opt.use_motion and iteration > 10000:
            branch_ev["motion"][0].record()
            esi_maps, ts_small_window = esi_maps_tuple
            # single GPU->CPU sync for all window timestamps
            ts_small_window = torch.stack(ts_small_window).detach().cpu().numpy()

            view_cams_motion = get_viewcams_from_spline(ts_small_window, Rspline, Tspline, cam_intri, device=device)
            # batched deform forward over all window timestamps (one launch instead of one per view)
            num_views = len(view_cams_motion)
            # sample BEFORE deform: event_motion_loss keeps only num_gs random centers anyway,
            # so running the MLP (with its autograd graph) on all N x num_views points is pure
            # waste and OOMs once densification grows N past ~160k
            xyz = gaussians.get_xyz.detach()
            num_gs = 2000  # keep in sync with sample_gs_center default in loss_event.py
            if num_gs < xyz.shape[0]:
                xyz = xyz[torch.randperm(xyz.shape[0], device=xyz.device)[:num_gs]]
            ts_motion = torch.tensor(ts_small_window / 1e9, dtype=torch.float32, device=device) # seconds, matches view.fid
            time_input_motion = ts_motion.view(num_views, 1).expand(num_views, xyz.shape[0]).reshape(-1, 1)
            d_xyz_motion, _, _ = deform.step(xyz.repeat(num_views, 1), time_input_motion)
            gs_centers = xyz.unsqueeze(0) + d_xyz_motion.view(num_views, xyz.shape[0], -1)
            event_motion_loss, batch_test = event_loss.event_motion_loss(gs_centers, depth_before.detach(), depth.detach(), 
                                                            'constant', esi_maps, view_cams_motion, K, dataset.is_color)            
            branch_ev["motion"][1].record()
                        
        # depth estimator is lazily initialized inside the depth-loss branch below,
        # so it stays in sync with the loss gate no matter which iteration it starts
        
        if iteration > opt.depth_iteration:
            event_spatial_loss = event_loss.event_spatial_loss(image, E_hat, weight = 0.025) # 0.025 for syn
            event_textureless_loss = event_loss.event_textureless_loss(E, E_hat, event_mask, events_threshold_negpos)
            if opt.use_depth:
                # lazy init: runs exactly once before the first depth loss call,
                # regardless of the loss gate (was previously a separate gate at
                # depth_iteration-1 which broke when the loss gate was moved earlier)
                if not getattr(depth_estimator, "_initialized", False):
                    print("Initializing depth estimator")
                    depth_estimator.initialize()
                    depth_estimator._initialized = True
                # mask out pixels without gaussian coverage: rendered depth is
                # premultiplied (no /alpha), so empty background reports depth ~0 and
                # log(1e-8) would poison the silog average; only covered pixels
                # (rasterizer alpha output) join the depth loss. DA3 inference is NOT
                # skipped - only the masked-out pixels are excluded from the loss.
                valid = torch.isfinite(depth[0]) & (alpha[0] > 0.5)
                valid_before = torch.isfinite(depth_before[0]) & (alpha_before[0] > 0.5)
                # pose-conditioned DA3 depth on both frames (scale-consistent by construction);
                # cached renders join the DA3 batch so Umeyama alignment has >= 3 camera centers.
                hist_images, hist_cams = None, None
                if opt.use_spline and len(render_history) > 0:
                    hist_images = [img for _, img in render_history]
                    hist_ts = np.array([ts for ts, _ in render_history]) # ns, matches all_events[:,0]
                    hist_cams = get_viewcams_from_spline(hist_ts, Rspline, Tspline, cam_intri, device=device)
                if valid.sum() > 0 and valid_before.sum() > 0:
                    event_depth_loss = depth_estimator.depth_silog_loss_pose(
                        depth_before, depth, image_before, image,
                        viewpoint_cam_before, viewpoint_cam, K,
                        hist_images=hist_images, hist_cams=hist_cams,
                        mask_before=valid_before, mask=valid)

        if rectify_mask is not None: # different normalization (cropped to render resolution before the loop)
            DSSIM_event = event_loss.event_ssim_loss(E * rectify_mask, E_hat * rectify_mask)
            Ll1_event = l1_loss(E * rectify_mask, E_hat * rectify_mask * event_mask)
            event_render_loss = ((1.0 - opt.lambda_event_dssim) * Ll1_event + opt.lambda_event_dssim * DSSIM_event) / (num_events / 1e6)
            # consider ignore highest 1% percent loss
            
            loss =  event_render_loss + (opt.lambda_event_warp * event_warp_loss + opt.lambda_event_flow * event_flow_loss + \
                    opt.lambda_event_motion * event_motion_loss) / (num_events / 1e6) + \
                    opt.lambda_event_depth * event_depth_loss + \
                    opt.lambda_event_textureless * event_textureless_loss + event_spatial_loss # + var_loss
        else:
            Ll1_event = l1_loss(E_normalized, E_hat_normalized * event_mask) 
            DSSIM_event = event_loss.event_ssim_loss(E_normalized, E_hat_normalized)
            event_render_loss = (1.0 - opt.lambda_event_dssim) * Ll1_event + opt.lambda_event_dssim * DSSIM_event
            loss =  event_render_loss + opt.lambda_event_warp * event_warp_loss + opt.lambda_event_flow * event_flow_loss + \
                    opt.lambda_event_motion * event_motion_loss + \
                    opt.lambda_event_depth * event_depth_loss + \
                    opt.lambda_event_textureless * event_textureless_loss + event_spatial_loss
        
        if not opt.use_spline:
            gt_image = viewpoint_cam.original_image.cuda()
            intensity_gt_img  = rgb2gray(viewpoint_cam.original_image)
            gt_image = intensity_gt_img
            Ll1 = l1_loss(image, gt_image)
            loss_rgb = (1.0 - opt.lambda_dssim) * Ll1 + opt.lambda_dssim * (1.0 - ssim(image, gt_image))
            loss = event_render_loss

        branch_ev["backward"][0].record()
        loss.backward()
        branch_ev["backward"][1].record()
        iter_end.record()

        if iteration % 100 == 0 and iteration > opt.warm_up:
            torch.cuda.synchronize()
            # branches disabled by config (e.g. use_contrast=False) never record their
            # events, and elapsed_time() raises on unrecorded pairs -> print '-' for those
            def _ms(pair):
                try:
                    return "{:.0f}ms".format(pair[0].elapsed_time(pair[1]))
                except RuntimeError:
                    return "-"
            print("[TIMER {}] deform={} contrast={} motion={} backward={} total={:.0f}ms".format(
                iteration, *(_ms(branch_ev[k]) for k in ("deform", "contrast", "motion", "backward")),
                iter_start.elapsed_time(iter_end)))

        if dataset.load2gpu_on_the_fly:
            viewpoint_cam.load2device('cpu')
            viewpoint_cam_before.load2device('cpu')

        with torch.no_grad():
            # cache this iteration's render + event timestamp for future depth-loss batches
            # (appended AFTER the loss consumed the buffer, so the current pair is not duplicated)
            if opt.use_spline:
                render_history.append((timestamp, image.detach().cpu()))
            # single GPU->CPU transfer for all logged scalars (avoids per-scalar .item() syncs)
            if opt.use_spline:
                log_scalars = torch.stack([
                    loss.detach(), Ll1_event.detach(), DSSIM_event.detach(),
                    event_textureless_loss.detach(), event_flow_loss.detach(),
                    event_depth_loss.detach(), event_motion_loss.detach(),
                    event_spatial_loss.detach()]).cpu().tolist()
            else:
                log_scalars = None
            # Progress bar
            ema_loss_for_log = 0.4 * (log_scalars[0] if log_scalars is not None else loss.item()) + 0.6 * ema_loss_for_log
            if iteration % 10 == 0:
                progress_bar.set_postfix({"Loss": f"{ema_loss_for_log:.{7}f}"})
                progress_bar.update(10)
            if iteration == opt.iterations:
                progress_bar.close()

            # Keep track of max radii in image-space for pruning
            gaussians.max_radii2D[visibility_filter] = torch.max(gaussians.max_radii2D[visibility_filter],
                                                                 radii[visibility_filter])

            # Log and save
            if not opt.use_spline:
                cur_ssim = training_report(tb_writer, iteration, loss_rgb, event_render_loss, event_textureless_loss, event_warp_loss, loss, iter_start.elapsed_time(iter_end),
                                        testing_iterations, E, E_hat, image, viewpoint_cam_before.original_image, scene, render, (pipe, background), deform,
                                        dataset.load2gpu_on_the_fly, dataset.is_6dof)
            else:
                cur_ssim = training_report_spline(tb_writer, iteration, Ll1_event, DSSIM_event, event_textureless_loss, event_warp_loss, event_flow_loss, 
                                                  event_spatial_loss, event_depth_loss, event_motion_loss, loss, iter_start.elapsed_time(iter_end),
                                        testing_iterations, E, E_hat, image, image_before, scene, render, (pipe, background), deform,
                                        dataset.load2gpu_on_the_fly, dataset.is_6dof, dataset.is_color, batch_test, log_scalars, dataset.is_blender)
            
            if iteration in testing_iterations:
                # float(): cur_ssim is a plain 0.0 (not a tensor) when every validation
                # view is GT-less (real-world spline timestamps) and metrics were skipped
                cur_ssim_val = float(cur_ssim)
                if cur_ssim_val > best_ssim:
                    best_ssim = cur_ssim_val
                    best_iteration = iteration

            if iteration in saving_iterations:
                print("\n[ITER {}] Saving Gaussians".format(iteration))
                scene.save(iteration)
                deform.save_weights(args.model_path, iteration)

            # Densification
            if iteration < opt.densify_until_iter:
                viewspace_point_tensor_densify = render_pkg_re["viewspace_points"]
                gaussians.add_densification_stats(viewspace_point_tensor_densify, visibility_filter)

                if iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0:
                    size_threshold = 20 if iteration > opt.opacity_reset_interval else None # 20#############
                    gaussians.densify_and_prune(opt.densify_grad_threshold, opt.min_opacity, scene.cameras_extent, size_threshold) # min_opacity: 0.005 default, 0.05 for syndata (yml)
                    print(f"[ITER {iteration}] Number of gaussians: {gaussians.get_xyz.shape[0]}, "
                          f"opacity mean={gaussians.get_opacity.mean().item():.4f} max={gaussians.get_opacity.max().item():.4f}")

                if (iteration % opt.opacity_reset_interval == 0) or (
                        dataset.white_background and iteration == opt.densify_from_iter):
                    op_before = gaussians.get_opacity
                    n_clamped = (op_before > 0.2).sum().item()
                    gaussians.reset_opacity()
                    print(f"[ITER {iteration}] opacity reset: clamped {n_clamped}/{op_before.shape[0]} points "
                          f"(>0.2), pre-reset mean={op_before.mean().item():.4f} -> post mean={gaussians.get_opacity.mean().item():.4f}")

            # Optimizer step
            if iteration < opt.iterations:
                gaussians.optimizer.step()
                gaussians.update_learning_rate(iteration)
                deform.optimizer.step()
                gaussians.optimizer.zero_grad(set_to_none=True)
                deform.optimizer.zero_grad()
                deform.update_learning_rate(iteration)
            

    print("Best SSIM = {} in Iteration {}".format(best_ssim, best_iteration))
    

def prepare_output_and_logger(args):
    if not args.model_path:
        if os.getenv('OAR_JOB_ID'):
            unique_str = os.getenv('OAR_JOB_ID')
        else:
            unique_str = str(uuid.uuid4())
        args.model_path = os.path.join("./output/", unique_str[0:10])

    # Set up output folder
    print("Output folder: {}".format(args.model_path))
    os.makedirs(args.model_path, exist_ok=True)
    with open(os.path.join(args.model_path, "cfg_args"), 'w') as cfg_log_f:
        cfg_log_f.write(str(Namespace(**vars(args))))

    # Create Tensorboard writer
    tb_writer = None
    if TENSORBOARD_FOUND:
        tb_writer = SummaryWriter(args.model_path)
    else:
        print("Tensorboard not available: not logging progress")
    return tb_writer

def training_report(tb_writer, iteration, loss_rgb, event_render_loss, event_textureless_loss, event_warp_loss, loss, elapsed, testing_iterations, 
                    E, E_hat, render_img, gt_img, scene: Scene, renderFunc,
                    renderArgs, deform, load2gpu_on_the_fly, is_6dof=False):
    if tb_writer:
        tb_writer.add_scalar('train_loss_patches/gray_loss', loss_rgb.item(), iteration)
        tb_writer.add_scalar('train_loss_patches/total_loss', loss.item(), iteration)
        tb_writer.add_scalar('train_loss_patches/event_render_loss', event_render_loss.item(), iteration)
        tb_writer.add_scalar('train_loss_patches/event_textureless_loss', event_textureless_loss.item(), iteration)
        tb_writer.add_scalar('train_loss_patches/event_warp_loss', event_warp_loss.item(), iteration)
        tb_writer.add_scalar('iter_time', elapsed, iteration)

    test_ssim = 0.0
    # Report test and samples of training set
    if iteration in testing_iterations:
        torch.cuda.empty_cache()
        validation_configs = ({'name': 'test', 'cameras': scene.getTestCameras()},
                              {'name': 'train',
                               'cameras': [scene.getTrainCameras()[idx % len(scene.getTrainCameras())] for idx in
                                           range(0, 200, 50)]}) # modify

        tb_writer.add_images("/intensity_log_train_set", E_hat[None], global_step=iteration)
        tb_writer.add_images("/esi_train_set", E[None], global_step=iteration)
        tb_writer.add_images("/diff_train_set", E[None]-E_hat[None], global_step=iteration)
        tb_writer.add_images("/render_train_set", render_img[None], global_step=iteration)
        tb_writer.add_images("/ground_truth_train_set", gt_img[None], global_step=iteration)
        
        for config in validation_configs:
            if config['cameras'] and len(config['cameras']) > 0:
                images = torch.tensor([], device=render_img.device)
                gts = torch.tensor([], device=gt_img.device)
                for idx, viewpoint in enumerate(config['cameras']):
                    if load2gpu_on_the_fly:
                        viewpoint.load2device()
                    fid = viewpoint.fid
                    xyz = scene.gaussians.get_xyz
                    time_input = fid.unsqueeze(0).expand(xyz.shape[0], -1)
                    d_xyz, d_rotation, d_scaling = deform.step(xyz.detach(), time_input)
                    image = torch.clamp(
                        renderFunc(viewpoint, scene.gaussians, *renderArgs, d_xyz, d_rotation, d_scaling, is_6dof)["render"],
                        0.0, 1.0)
                    if viewpoint.original_image is not None:
                        gt_image = torch.clamp(viewpoint.original_image.to("cuda"), 0.0, 1.0)
                    else:
                        gt_image = torch.zeros_like(image)
                    images = torch.cat((images, image.unsqueeze(0)), dim=0)
                    gts = torch.cat((gts, gt_image.unsqueeze(0)), dim=0)

                    if load2gpu_on_the_fly:
                        viewpoint.load2device('cpu')
                    if tb_writer and (idx < 5):
                        tb_writer.add_images(config['name'] + "_view_{}/render_test_set".format(viewpoint.image_name),
                                             image[None], global_step=iteration)

                l1_test = l1_loss(images, gts)
                ssim_test = ssim(images, gts)
                if config['name'] == 'test' or len(validation_configs[0]['cameras']) == 0:
                    test_ssim = ssim_test
                print("\n[ITER {}] Evaluating {}: L1 {} SSIM {}".format(iteration, config['name'], l1_test, ssim_test))
                if tb_writer:
                    tb_writer.add_scalar(config['name'] + '/loss_viewpoint - l1_loss', l1_test, iteration)
                    tb_writer.add_scalar(config['name'] + '/loss_viewpoint - ssim', ssim_test, iteration)

        if tb_writer:
            tb_writer.add_histogram("scene/opacity_histogram", scene.gaussians.get_opacity, iteration)
            tb_writer.add_scalar('total_points', scene.gaussians.get_xyz.shape[0], iteration)
        torch.cuda.empty_cache()

    return test_ssim

def correct_color(pred, ref):
    # torch port of eval/eval_syn.ipynb's correct_color: per-channel linear fit (a*x+b)
    # of the render onto the GT (event-only training drifts the global color scale).
    corrected = torch.empty_like(pred)
    for c in range(pred.shape[0]):
        p = pred[c].reshape(-1)
        r = ref[c].reshape(-1)
        var = (p - p.mean()).pow(2).mean()
        a = ((p - p.mean()) * (r - r.mean())).mean() / (var + 1e-12)
        b = r.mean() - a * p.mean()
        corrected[c] = a * pred[c] + b
    return corrected


def training_report_spline(tb_writer, iteration, Ll1_event, DSSIM_event, event_textureless_loss, event_warp_loss, event_flow_loss,
                            event_spatial_loss, event_depth_loss, event_motion_loss, loss, elapsed, testing_iterations, 
                    E, E_hat, render_img, image_before, scene: Scene, renderFunc,
                    renderArgs, deform, load2gpu_on_the_fly, is_6dof=False, is_color = False, batch_test = None, log_scalars = None, is_blender = True):
    if tb_writer:
        if log_scalars is not None:  # pre-fetched with a single GPU->CPU transfer
            loss_v, ll1_v, dssim_v, tex_v, flow_v, depth_v, motion_v, spatial_v = log_scalars
        else:
            loss_v = loss.item(); ll1_v = Ll1_event.item(); dssim_v = DSSIM_event.item()
            tex_v = event_textureless_loss.item(); flow_v = event_flow_loss.item()
            depth_v = event_depth_loss.item(); motion_v = event_motion_loss.item(); spatial_v = event_spatial_loss.item()
        tb_writer.add_scalar('train_loss_patches/total_loss', loss_v, iteration)
        tb_writer.add_scalar('train_loss_patches/Ll1_event', ll1_v, iteration)
        tb_writer.add_scalar('train_loss_patches/DSSIM_event', dssim_v, iteration)
        tb_writer.add_scalar('train_loss_patches/event_textureless_loss', tex_v, iteration)
        # tb_writer.add_scalar('train_loss_patches/event_warp_loss', event_warp_loss.item(), iteration)
        tb_writer.add_scalar('train_loss_patches/event_flow_loss', flow_v, iteration)
        tb_writer.add_scalar('train_loss_patches/event_depth_loss', depth_v, iteration)
        tb_writer.add_scalar('train_loss_patches/event_motion_loss', motion_v, iteration)
        # tb_writer.add_scalar('train_loss_patches/event_white_balance_loss', event_white_balance_loss.item(), iteration)
        tb_writer.add_scalar('train_loss_patches/event_spatial_loss', spatial_v, iteration)
        tb_writer.add_scalar('iter_time', elapsed, iteration)
        tb_writer.add_scalar('num_gaussians', scene.gaussians.get_xyz.shape[0], iteration)

    test_ssim = 0.0
    # Report test and samples of training set
    if iteration in testing_iterations:
        torch.cuda.empty_cache()
        validation_configs = ({'name': 'test', 'cameras': scene.getTestCameras()},
                              {'name': 'train',
                               'cameras': [scene.getTrainCameras()[idx % len(scene.getTrainCameras())] for idx in
                                           range(0, 200, 50)]}) # modify

        tb_writer.add_images("/intensity_log_train_set", E_hat[None], global_step=iteration)
        tb_writer.add_images("/esi_train_set", E[None], global_step=iteration)
        tb_writer.add_images("/diff_train_set", E[None]-E_hat[None], global_step=iteration)
        tb_writer.add_images("/render_train_set", render_img[None], global_step=iteration)
        tb_writer.add_images("/render_train_set_before", image_before[None], global_step=iteration)
        if batch_test is not None:
            batch_test = torch.sum(batch_test, dim=0, keepdim=True)
            min_batch = torch.min(batch_test)
            max_batch = torch.max(batch_test)
            nomalize_batch = (batch_test-min_batch)/(max_batch-min_batch)
            tb_writer.add_images("/batch_test", nomalize_batch[None], global_step=iteration)

        for config in validation_configs:
            if config['cameras'] and len(config['cameras']) > 0:
                images = torch.tensor([], device=render_img.device)
                gts = torch.tensor([], device=render_img.device)
                for idx, viewpoint in enumerate(config['cameras']):
                    if load2gpu_on_the_fly:
                        viewpoint.load2device()
                    fid = viewpoint.fid
                    xyz = scene.gaussians.get_xyz
                    time_input = fid.unsqueeze(0).expand(xyz.shape[0], -1)
                    d_xyz, d_rotation, d_scaling = deform.step(xyz.detach(), time_input)
                    if not is_blender:
                        d_xyz, d_rotation, d_scaling = 0.05 * d_xyz, 0.05 * d_rotation, 0.05 * d_scaling
                    image = torch.clamp(
                        renderFunc(viewpoint, scene.gaussians, *renderArgs, d_xyz, d_rotation, d_scaling, is_6dof)["render"],
                        0.0, 1.0)
                    # spline-sampled real-world timestamps have no GT frame: skip those
                    # views for metrics (a zeros placeholder would make correct_color
                    # collapse the render to zeros -> mse 0 -> PSNR inf)
                    if viewpoint.original_image is None:
                        if load2gpu_on_the_fly:
                            viewpoint.load2device('cpu')
                        continue
                    gt_image = torch.clamp(viewpoint.original_image.to("cuda"), 0.0, 1.0)
                    if not is_color:
                        image = image[0, :, :].unsqueeze(0)
                        gt_image = rgb2gray(gt_image)
                    # align the render's per-channel distribution to GT before metrics,
                    # same correction as eval/eval_syn.ipynb
                    image = correct_color(image, gt_image)
                    images = torch.cat((images, image.unsqueeze(0)), dim=0)
                    gts = torch.cat((gts, gt_image.unsqueeze(0)), dim=0)

                    if load2gpu_on_the_fly:
                        viewpoint.load2device('cpu')
                    if tb_writer and (idx < 5):
                        tb_writer.add_images(config['name'] + "_view_{}/render_test_set".format(viewpoint.image_name),
                                             image[None], global_step=iteration)
                        tb_writer.add_images(config['name'] + "_view_{}/render_test_set_gt".format(viewpoint.image_name),
                                             gt_image[None], global_step=iteration) 

                if images.numel() == 0: # every view GT-less (real-world spline test timestamps)
                    print("\n[ITER {}] Evaluating {}: no GT frames available, metrics skipped".format(iteration, config['name']))
                else:
                    l1_test = l1_loss(images, gts)
                    ssim_test = ssim(images, gts)

                    if config['name'] == 'test' or len(validation_configs[0]['cameras']) == 0:
                        test_ssim = ssim_test
                    print("\n[ITER {}] Evaluating {}: L1 {} SSIM {}".format(iteration, config['name'], l1_test, ssim_test))
                    if tb_writer:
                        tb_writer.add_scalar(config['name'] + '/loss_viewpoint - l1_loss', l1_test, iteration)
                        tb_writer.add_scalar(config['name'] + '/loss_viewpoint - ssim', ssim_test, iteration)

        if tb_writer:
            tb_writer.add_histogram("scene/opacity_histogram", scene.gaussians.get_opacity, iteration)
            tb_writer.add_scalar('total_points', scene.gaussians.get_xyz.shape[0], iteration)
        torch.cuda.empty_cache()

    return test_ssim


if __name__ == "__main__":
    # Set up command line argument parser
    parser = ArgumentParser(description="Training script parameters")
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    parser.add_argument('--ip', type=str, default="127.0.0.1")
    parser.add_argument('--port', type=int, default=6009)
    parser.add_argument('--detect_anomaly', action='store_true', default=False)
    parser.add_argument("--test_iterations", nargs="+", type=int,
                        default=[5000, 6000, 7_000] + list(range(10000, 40001, 1000)))
    parser.add_argument("--save_iterations", nargs="+", type=int, default=[7_000, 10_000, 15_000, 20_000, 30_000, 40000])
    parser.add_argument("--quiet", action="store_true")

    parser.add_argument('--config', default=None, type=str,
                        help="yml config overriding defaults, e.g. config/butterfly.yml (CLI flags still win)")

    # peek at --config first so yml values become the new defaults before the real parse
    args_pre, _ = parser.parse_known_args(sys.argv[1:])
    if args_pre.config is not None:
        apply_yaml_config(parser, args_pre.config)

    args = parser.parse_args(sys.argv[1:])
    args.save_iterations.append(args.iterations)

    print("Optimizing " + args.model_path)

    # Initialize system state (RNG)
    safe_state(args.quiet)

    # Start GUI server, configure and run training
    torch.autograd.set_detect_anomaly(args.detect_anomaly)
    training(lp.extract(args), op.extract(args), pp.extract(args), args.test_iterations, args.save_iterations, args)

    # All done
    print("\nTraining complete.")
