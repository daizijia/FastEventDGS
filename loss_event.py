import torch
import torch.nn as nn
import torch.nn.functional as F
from pytorch_msssim import SSIM
from utils.flow_utils import get_deltaL, project_points_to_image
from utils.image_utils import bayer_filter, calculate_spatial_gradients, inv_bayer_filter

class EventLoss(nn.Module):

    def __init__(self, device):
        super(EventLoss, self).__init__()
        self.mse_loss = nn.MSELoss()
        self.device = device
        # cached SSIM module: avoids re-instantiating a conv module (and CPU->GPU buffer
        # transfer) on every event_ssim_loss call
        self.ssim_module = SSIM(data_range=1.0, size_average=True, channel=1).to(device)

    def event_component(self, events:torch.Tensor, rendered:torch.Tensor, rendered_before:torch.Tensor,
                           events_threshold_negpos:torch.Tensor, map_num = 5):
        h, w = rendered.shape[1], rendered.shape[2]
        esi_map, event_mask, esi_maps_tuple = self.events_single_integral_new(events, h, w, events_threshold_negpos, map_num)
        E = esi_map
        if rendered.shape[0] == 1:
            E_hat = torch.log(rendered + 1e-6) - torch.log(rendered_before + 1e-6) #[1,H,W]
        else: # rendered is rgb image
            bayer_img = bayer_filter(rendered)
            bayer_img_before = bayer_filter(rendered_before)
            E_hat = torch.log(bayer_img + 1e-6) - torch.log(bayer_img_before + 1e-6) #[1,H,W]
        
        event_mask = event_mask.unsqueeze(0)
        
        return E, E_hat, event_mask, esi_maps_tuple


    def event_textureless_loss(self, E, E_hat, event_mask, events_threshold_negpos):
        res = torch.abs(E - E_hat)
        res = res * ~ event_mask
        loss = torch.relu(res - events_threshold_negpos[0]) 
        return loss.mean()
    
    def events_single_integral_new(self, events:torch.Tensor, h:int, w:int, events_threshold_negpos:torch.Tensor, map_num = 5):

        esi_maps = []
        ts = []

        x = events[:, 1].long()
        y = events[:, 2].long()
        p = events[:, 3]
        t = events[:, 0]

        step = x.shape[0] // map_num
        for i in range(map_num):
            esi_map = torch.zeros((h+1, w+1, 2), dtype=torch.float32, device=events.device)
            x_start = x[i*step:(i+1)*step]
            y_start = y[i*step:(i+1)*step]
            p_start = p[i*step:(i+1)*step]
            ts.append(t[i*step])
            neg_mask = p_start < 0
            pos_mask = ~neg_mask 

            p_scaled = torch.zeros_like(p_start)
            p_scaled[neg_mask] = p_start[neg_mask] * events_threshold_negpos[0]
            p_scaled[pos_mask] = p_start[pos_mask] * events_threshold_negpos[1]

            esi_map.index_put_((y_start, x_start, neg_mask.long()), p_scaled, accumulate=True)
            esi_map = esi_map[:h, :w]
            esi_map = esi_map.permute(2,0,1)
            esi_map = esi_map.sum(dim=0, keepdim=True)
            esi_maps.append(esi_map)
        esi_maps = torch.stack(esi_maps, dim=0) # [b, 1, H, W]
        esi_map = torch.sum(esi_maps, dim=0) # [1, H, W]
        event_mask = torch.zeros((h+1, w+1), dtype=torch.bool, device=events.device)
        event_mask[y, x] = True 
        event_mask = event_mask[:h, :w]

        return esi_map, event_mask, (esi_maps, ts)

    def events_single_integral(self, events:torch.Tensor, h:int, w:int, events_threshold_negpos:torch.Tensor, map_num = 5):

        esi_maps = []
        esi_map = torch.zeros((h, w, 2), dtype=torch.float32, device=events.device)
        x = events[:, 1].long()
        y = events[:, 2].long()
        p = events[:, 3]

        neg_mask = p < 0
        pos_mask = ~neg_mask 

        p_scaled = torch.zeros_like(p)
        p_scaled[neg_mask] = p[neg_mask] * events_threshold_negpos[0]
        p_scaled[pos_mask] = p[pos_mask] * events_threshold_negpos[1]

        esi_map.index_put_((y, x, neg_mask.long()), p_scaled, accumulate=True)
        esi_map = esi_map.permute(2,0,1)
        esi_map = esi_map.sum(dim=0, keepdim=True)

        event_mask = torch.zeros((h, w), dtype=torch.bool, device=events.device)
        event_mask[y, x] = True 

        return esi_map, event_mask, esi_maps

    def event_ssim_loss(self, E, E_hat,data_range=1.0, size_average=True, channel=1):

        X = E.unsqueeze(0) # (1,H,W) to (1,1,H,W)
        Y = E_hat.unsqueeze(0) # (1,H,W) to (1,1,H,W)
        
        if data_range == 1.0 and size_average and channel == 1:
            ssim_module = self.ssim_module # cached module on self.device
        else: # fall back to on-the-fly construction for non-default params
            ssim_module = SSIM(data_range=data_range, size_average=size_average, channel=channel).to(X.device)
        ssim_loss = 1 - ssim_module(X, Y)
        return ssim_loss
    
    def event_spatial_loss(self, rendered_intensity, E_hat, weight = 0.05):

        log_intensity_pred = torch.log(rendered_intensity + 1e-6) # [1, h, w]
        x_grad = log_intensity_pred[:, 1:, :] - log_intensity_pred[:, 0:-1, :]
        y_grad = log_intensity_pred[:, :, 1:] - log_intensity_pred[:, :, 0:-1]
        spatial_loss = weight * (
            x_grad.abs().mean() + y_grad.abs().mean() + E_hat.abs().mean()
        )
        return spatial_loss

    def event_flow_loss(self, img_before, events, flow, rectify_mask):
        """
        img_before: [1, H, W] / [3, H, W] lastest reconstructed image
        optical_flows: a list of [H, W, 2] flows
        """
        h, w = img_before.shape[1], img_before.shape[2]
        event_deltaL, event_mask, _ = self.events_single_integral(events, h, w, torch.tensor([0.1, 0.1]))

        if rectify_mask is not None:
            event_mask = event_mask * rectify_mask

        # event-support gate: zero flow outside the event support (no supervision value
        # there); the mask is grad-free, so masked-in pixels still backprop.
        flow = flow * event_mask.unsqueeze(-1).to(flow.dtype)
        # robust plausibility gate: floater clusters produce radial fan flow far above
        # the true motion; zero flow above 5x the on-mask median (4px floor for early iters).
        with torch.no_grad():
            mag = flow.norm(dim=-1)
            med = mag[event_mask].median() if event_mask.any() else mag.median()
            thr = torch.clamp(5.0 * med, min=4.0)
            flow = torch.where(mag.unsqueeze(-1) <= thr, flow, torch.zeros_like(flow))

        if img_before.shape[0] == 3:
            grad_x_r, grad_y_r, grad_magnitude_r = calculate_spatial_gradients(img_before[0].unsqueeze(0))
            grad_x_b, grad_y_b, grad_magnitude_b = calculate_spatial_gradients(img_before[1].unsqueeze(0))
            grad_x_g, grad_y_g, grad_magnitude_g = calculate_spatial_gradients(img_before[2].unsqueeze(0))
            pred_deltaL_r = get_deltaL(grad_x_r, grad_y_r, flow)
            pred_deltaL_b = get_deltaL(grad_x_b, grad_y_b, flow)
            pred_deltaL_g = get_deltaL(grad_x_g, grad_y_g, flow)
            
            pred_deltaL = torch.cat([pred_deltaL_r, pred_deltaL_b, pred_deltaL_g], dim=1)
            pred_deltaL = bayer_filter(pred_deltaL[0])
            pred_deltaL = pred_deltaL.unsqueeze(0)
        else:
            grad_x, grad_y, grad_magnitude = calculate_spatial_gradients(img_before) # then bayer filter?
            pred_deltaL = get_deltaL(grad_x, grad_y, flow)

        # pred_deltaL ~ L_b(p) - L_b(p-f) is the NEGATED event observation, so event+pred
        # cancels when the flow is correct. sqrt-norm is NaN-safe at x=0 (backward 0/0);
        # restricting it to the event support keeps outlier pixels from absorbing the scale.
        def _l2norm(x):
            return x / torch.sqrt((event_mask * x * x).sum() + 1e-12)
        Loss = event_mask * torch.abs(_l2norm(event_deltaL[0]) + _l2norm(pred_deltaL[0, 0]))
        # mean over ALL pixels keeps the loss scale (and the tuned lambda weighting) unchanged
        return Loss.mean()

    def event_motion_loss(self, gs_centers, depth_map_before, depth_map, patch_type, esi_maps, view_cams, K, is_color = False):
        """
        gs_center:  [b, n, 3]
        esi_map: [b, 1, H, W]  TODO: using time image representation
        view_cams: list for each esi_map  
        for xyz in each patch compute it's patch density(corvariance, sift feature and so on ), 
        then let them almost similar (should invariant to rotation translation scale)
        """
        # sample gs_center
        gs_index = self.sample_gs_center(gs_centers[0], type = 'random')
        gs_downsample = gs_centers[:, gs_index, :]
        h,w = esi_maps[0].shape[1:]
        patches = []
        valid_masks = []
        mean_2ds = []
        for i, view_cam in enumerate(view_cams):
            mean_2d, depth, valid_mask = project_points_to_image(gs_downsample[i], view_cam, K)
            if i == 0:
                depth_mask = self.filter_valid_center(mean_2d, depth, depth_map_before, depth_map)
            valid_masks.append(valid_mask)
            mean_2ds.append(mean_2d)
        valid_mask = torch.all(torch.stack(valid_masks, dim=0), dim=0)
        final_mask = torch.logical_and(valid_mask, depth_mask)
        if final_mask.sum() == 0: # no center survived the depth/validity filters (common right
            # after warm_up, while depth maps are still coarse): get_patch_size would return an
            # empty tensor and split_batch's torch.max(patch_size) raises on numel()==0
            return torch.tensor(0.0, device=gs_centers.device), None
        mean_2ds = torch.stack(mean_2ds, dim=0)
        mean_2ds = mean_2ds[:,final_mask,:]
        patch_size = self.get_patch_size(mean_2ds[0], esi_maps[0], patch_type)

        for i in range(mean_2ds.shape[0]):
            patch_size = self.get_patch_size(mean_2ds[i], esi_maps[i], patch_type)
            if is_color:
                esi_map = inv_bayer_filter(esi_maps[i]) # upsample to orginal 
                esi_map = F.interpolate(esi_map.unsqueeze(0), size=(h, w), mode='bilinear', align_corners=False)
                esi_map = esi_map.squeeze(0)
            else:
                esi_map = esi_maps[i] 
            patch = self.split_batch(mean_2ds[i], esi_map, patch_size) # [n,c,h,w]
            patches.append(patch)

        patches = torch.stack(patches, dim=0) # [b, n, c, h, w]
        if patches.shape[1] == 0: # no valid center passed the filters: min/max and mse would fail
            return torch.tensor(0.0, device=patches.device), None
        # per-patch standardization + variance filter (replaces the global min/max norm):
        # each patch uses its own mean/std (not detached -> affine-invariant, no flattening
        # degenerate), and near-flat patches are dropped from supervision.
        patch_flat = patches.flatten(2)                                # [b, n, c*h*w]
        patch_mean = patch_flat.mean(dim=2)                            # [b, n]
        patch_std = patch_flat.std(dim=2)                              # [b, n]
        # adaptive floor: 10% of the typical patch std, with an absolute minimum so an
        # all-flat stack (pure sampling noise) drops out entirely instead of being supervised
        std_floor = torch.clamp(0.1 * patch_std.median(), min=1e-3)
        informative = (patch_std > std_floor).all(dim=0)               # [n] structured in every view
        if informative.sum() == 0:
            return torch.tensor(0.0, device=patches.device), None
        patches = patches[:, informative]
        patch_mean = patch_mean[:, informative]
        patch_std = patch_std[:, informative]
        patches = (patches - patch_mean[:, :, None, None, None]) / (patch_std[:, :, None, None, None] + 1e-6)
        view1 = patches[:-1]
        view2 = patches[1:]
        loss = self.mse_loss(view1, view2)

        # test: pick a random PATCH (dim 1), not a view index (dim 0, size V)
        random_idx = torch.randperm(patches.shape[1])[0]
        test = patches[:,random_idx,:,:,:] # bchw
        b, c, h, w = test.shape
        test = test.permute(1, 2, 0, 3).reshape(c, h, -1)
        
        return loss, test
    
    def sample_gs_center(self, gs_center, num_gs=5000, type = 'random', opacity_mask = None):
        """
        random sample
        according to opacity
        """
        if type == 'random':
            if num_gs > gs_center.shape[0]:
                index = torch.arange(gs_center.shape[0])
            else:
                random_idx = torch.randperm(gs_center.shape[0])[:num_gs]
                index = random_idx
        elif type == 'opacity':
            index = opacity_mask
        elif type == 'all':
            index = torch.arange(gs_center.shape[0])
        else:
            raise ValueError(f"Invalid type: {type}")
        
        return index

    def get_patch_size(self, gs_2d_center, esi_maps, type='constant'):
        """
        according to esi_maps
        """
        if type == 'constant':
            patch_size = torch.ones(gs_2d_center.shape[0],device=gs_2d_center.device) * 40
        elif type == 'adaptive':
            pass
        else:
            raise ValueError(f"Invalid type: {type}")
        
        return patch_size

    def split_batch(self, gs_2d_center, esi_map, patch_size):
        """
        Args:
            gs_center (torch.Tensor): Batch of center coordinates (x, y), shape [n, 2].
            esi_map (torch.Tensor): The source map, shape [c, H, W].
            patch_size (torch.Tensor): Batch of patch sizes, shape [n].

        Returns:
            torch.Tensor: A batch of extracted patches, shape [n, c, max_patch_size, max_patch_size].
        """
        c, h, w = esi_map.shape[:]
        n = gs_2d_center.shape[0]
        device = esi_map.device
        dtype = esi_map.dtype
        max_size = torch.max(patch_size).int().item()

        # Calculate patch boundaries for all patches at once (vectorized)
        y_min = gs_2d_center[:, 1] - patch_size / 2
        x_min = gs_2d_center[:, 0] - patch_size / 2
        y_max = y_min + patch_size
        x_max = x_min + patch_size

        # pad the esi_map
        max_pad_top = torch.max(torch.tensor(0, device=device), -torch.min(y_min)).int().item()
        max_pad_left = torch.max(torch.tensor(0, device=device), -torch.min(x_min)).int().item()
        max_pad_bottom = torch.max(torch.tensor(0, device=device), torch.max(y_max) - h).int().item()
        max_pad_right = torch.max(torch.tensor(0, device=device), torch.max(x_max) - w).int().item()

        padded_map = F.pad(esi_map, (max_pad_left, max_pad_right, max_pad_top, max_pad_bottom))
        padded_h, padded_w = padded_map.shape[-2:]

        yy, xx = torch.meshgrid(
            torch.arange(max_size, device=device, dtype=dtype),
            torch.arange(max_size, device=device, dtype=dtype),
            indexing='ij'
        )
        base_grid = torch.stack([xx, yy], dim=-1)  # Shape: [max_size, max_size, 2]

        top_left_x = gs_2d_center[:, 0] + max_pad_left - patch_size / 2
        top_left_y = gs_2d_center[:, 1] + max_pad_top - patch_size / 2
        
        top_left = torch.stack([top_left_x, top_left_y], dim=-1).view(n, 1, 1, 2)

        sampling_grid_pixels = base_grid + top_left # Shape: [n, max_size, max_size, 2]

        sampling_grid_norm = sampling_grid_pixels.clone()
        sampling_grid_norm[..., 0] = 2 * sampling_grid_pixels[..., 0] / (padded_w - 1) - 1
        sampling_grid_norm[..., 1] = 2 * sampling_grid_pixels[..., 1] / (padded_h - 1) - 1

        input_tensor = padded_map.unsqueeze(0).expand(n, -1, -1, -1)
    
        extracted_patches = F.grid_sample(
            input_tensor,
            sampling_grid_norm,
            mode='bilinear',
            padding_mode='zeros',
            align_corners=False
        )
        return extracted_patches

    def filter_valid_center(self, gs_2d_center, depth, depth_map_before, depth_map):
        """
        1. filter out the center out of image(while projecting, this part already done)
        2. filter out the center with obviously lower depth in depth_map
        TODO: check the mask
        """
        # filter out the center with obviously lower depth in depth_map
        x_center = gs_2d_center[:, 0].long()
        y_center = gs_2d_center[:, 1].long()
        final_mask = torch.zeros(x_center.shape[0], dtype=torch.bool, device=x_center.device)
        valid_mask = torch.logical_and(
            torch.logical_and(x_center >= 0, x_center < depth_map.shape[2]),
            torch.logical_and(y_center >= 0, y_center < depth_map.shape[1])
        ).to(x_center.device)
        mean_depth_diff = torch.mean(depth_map[0, y_center[valid_mask], x_center[valid_mask]]-depth[valid_mask], dim=0)
        depth_mask1 = (depth[valid_mask] + mean_depth_diff) > depth_map_before[0, y_center[valid_mask], x_center[valid_mask]]
        depth_mask2 = (depth[valid_mask] + mean_depth_diff) > depth_map[0, y_center[valid_mask], x_center[valid_mask]]
        depth_mask = torch.logical_and(depth_mask1, depth_mask2)
        final_mask[valid_mask] = depth_mask
        return final_mask
