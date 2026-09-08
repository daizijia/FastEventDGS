import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F

###Motion-gs###
class BackprojectDepth(nn.Module):
    """Layer to transform a depth image into a point cloud
    """
    def __init__(self, batch_size, height, width):
        super(BackprojectDepth, self).__init__()

        self.batch_size = batch_size
        self.height = height
        self.width = width

        meshgrid = np.meshgrid(range(self.width), range(self.height), indexing='xy')
        self.id_coords = np.stack(meshgrid, axis=0).astype(np.float32)
        self.id_coords = nn.Parameter(torch.from_numpy(self.id_coords),
                                      requires_grad=False)

        self.ones = nn.Parameter(torch.ones(self.batch_size, 1, self.height * self.width),
                                 requires_grad=False)

        self.pix_coords = torch.unsqueeze(torch.stack(
            [self.id_coords[0].view(-1), self.id_coords[1].view(-1)], 0), 0)
        self.pix_coords = self.pix_coords.repeat(batch_size, 1, 1)
        self.pix_coords = nn.Parameter(torch.cat([self.pix_coords, self.ones], 1),
                                       requires_grad=False)

    def forward(self, depth, inv_K):
        cam_points = torch.matmul(inv_K[:, :3, :3], self.pix_coords)
        cam_points = depth.view(self.batch_size, 1, -1) * cam_points
        cam_points = torch.cat([cam_points, self.ones], 1)
        return cam_points


class Project3D(nn.Module):
    """Layer which projects 3D points into a camera with intrinsics K and at position T
    """
    def __init__(self, batch_size, height, width, eps=1e-7):
        super(Project3D, self).__init__()

        self.batch_size = batch_size
        self.height = height
        self.width = width
        self.eps = eps

    def forward(self, points, K, T):
        # Points: B 4 HW 
        # K：B 4 4
        # T: B 4 4
        P = torch.matmul(K, T)[:, :3, :]  # B 3 4
        cam_points = torch.matmul(P, points)  # B 4 HW 
        pix_coords = cam_points[:, :2, :] / (cam_points[:, 2:3, :] + self.eps)  # B 2 HW
        pix_coords = pix_coords.view(self.batch_size, 2, self.height, self.width) # B 2 H W
        pix_coords = pix_coords.permute(0, 2, 3, 1) # B H W 2
        # normalize
        _pix_coords_ = torch.clone(pix_coords)
        _pix_coords_[..., 0] /= self.width - 1
        _pix_coords_[..., 1] /= self.height - 1
        _pix_coords_ = (_pix_coords_ - 0.5) * 2
        return _pix_coords_, pix_coords
    

def calculate_camera_flow(depth1, cam1, cam2):
    H, W = depth1.shape[-2:] # depth1: (B) (1) H W
    backprojdepth = BackprojectDepth(1, H, W).cuda()
    project3d = Project3D(1, H, W).cuda()
    inv_K1 = torch.linalg.inv(cam1.intrinsic.cuda())[None] # B 4 4
    K2 = cam2.intrinsic.cuda()[None] # B 4 4
    T12 = torch.matmul(torch.linalg.inv(cam2.extrinsic.cuda()), 
                     cam1.extrinsic.cuda())[None] # B 4 4
    points_3d = backprojdepth(depth1, inv_K1) # B 4 HW
    _, pixel_coords = project3d(points_3d, K2, T12) # B H W 2
    pixel_coords = pixel_coords.permute(0, 3, 1, 2) # B 2 H W
    ori_coords = backprojdepth.pix_coords.view(1, 3, H, W)[:, :2] # B 2 H W
    camere_flow = pixel_coords - ori_coords # B 2 H W
    return camere_flow[0] # 2 H W

def get_deltaL(grad_x, grad_y, flow):
    """
    grad_x, grad_y: [1, h, w]
    flow: [2, h, w]
    """
    # create warping matrix
    h, w = grad_x.shape[1:]
    y_coords = torch.arange(h, dtype=torch.float32, device=grad_x.device)
    x_coords = torch.arange(w, dtype=torch.float32, device=grad_x.device)
    y_grid, x_grid = torch.meshgrid(y_coords, x_coords, indexing='ij')
    indices = torch.stack([y_grid, x_grid], dim=0)

    flow = flow.permute(2, 0, 1)

    warp_y = indices[0:1, :, :] - flow[1:2, :, :]
    warp_x = indices[1:2, :, :] - flow[0:1, :, :]

    warp_y = 2 * warp_y / (h - 1) - 1
    warp_x = 2 * warp_x / (w - 1) - 1

    grid_pos = torch.cat([warp_x, warp_y], dim=0).permute(1, 2, 0)
    
    # grad_x = grad_x.to(grid_pos.dtype)
    # grad_y = grad_y.to(grid_pos.dtype)
    # warp gradients
    warp_grad_x = F.grid_sample(grad_x.unsqueeze(0), grid_pos.unsqueeze(0), 
                                mode="bilinear", padding_mode="zeros",align_corners=True)
    warp_grad_y = F.grid_sample(grad_y.unsqueeze(0), grid_pos.unsqueeze(0), 
                                mode="bilinear", padding_mode="zeros",align_corners=True)

    pred_deltaL = warp_grad_x * flow[0:1, :, :] + warp_grad_y * flow[1:2, :, :]
    
    return pred_deltaL

def project_points_to_image(points, view_cam, intri):

    """
    points: [n, 3]
    extrinsic: [4, 4]
    intrinsic: [3, 3]
    """
    def recover_pose(R,T):
        pose = np.eye(4)
        R = R.T
        T = T
        pose[:3, :3] = R
        pose[:3, 3] = T
        return torch.from_numpy(pose).to(device='cuda')

    points_homo = torch.cat((points, torch.ones_like(points[:, 0:1])), dim=1)
    
    pose = recover_pose(view_cam.R, view_cam.T)
    pose = pose.type(points_homo.dtype)
    P_camera = pose @ points_homo.T

    depth = P_camera[2, :].clone()
    # functional (no in-place): in-place row division on P_camera breaks autograd's
    # version check on the P_camera[2,:] slice saved for backward (AsStridedBackward)
    P_camera = torch.cat([P_camera[:3, :] / P_camera[2:3, :], P_camera[3:4, :]], dim=0)
    mean2d = (intri @ P_camera).T
    mean2d = mean2d[:, :2]

    # only keep the points in the image
    valid_mask = torch.logical_and(
        torch.logical_and(mean2d[:, 0] >= 0, mean2d[:, 0] < view_cam.image_width),
        torch.logical_and(mean2d[:, 1] >= 0, mean2d[:, 1] < view_cam.image_height)
    )
    
    return mean2d, depth, valid_mask


