import torch
import torch.nn as nn
import numpy as np

# default checkpoint dir of Depth-Anything-3 (config.json + model.safetensors, da3-large)
DA3_DEFAULT_CKPT = "/home/daizj/data/Depth-Anything-3/ckpts"

class DepthEstimator:

    def __init__(self, model_path = None, backend = "vggt", da3_ckpt = DA3_DEFAULT_CKPT):
        # backend: "vggt" or "da3" (Depth-Anything-3)
        self.model_path = model_path
        self.backend = backend
        self.da3_ckpt = da3_ckpt

    def initialize(self):
        if self.backend == "da3":
            self._initialize_da3()
        else:
            self._initialize_vggt()

    def _initialize_vggt(self):
        from vggt.models.vggt import VGGT # lazy import: only required for the vggt backend
        self.model = VGGT()
        self.dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 10 else torch.float16
        _URL = "https://hf-mirror.com/facebook/VGGT-1B/resolve/main/model.pt"
        if self.model_path is None:
            self.model.load_state_dict(torch.hub.load_state_dict_from_url(_URL))
        else:
            self.model.load_state_dict(torch.load(self.model_path))
        self.model.eval()
        model_size = get_model_size_mb(self.model)
        print(f"Model size: {model_size:.2f} MB")
        
        device_num = find_available_gpu(model_size) # return integer of gpu id
        if device_num is not None:
            self.device = f"cuda:{device_num}"
        self.model = self.model.to(self.device)

    def _initialize_da3(self):
        # requires: pip install -e /home/daizj/data/Depth-Anything-3 --no-deps
        # (plus evo/omegaconf etc. in the training env)
        from depth_anything_3.api import DepthAnything3 # lazy import
        # silence DA3's per-inference INFO logger spam (one line per forward in output.txt);
        # it reads DA3_LOG_LEVEL only once at import, so set the singleton's level directly
        from depth_anything_3.utils.logger import logger as da3_logger
        da3_logger.level = 1 # LOG_LEVELS: ERROR=0, WARN=1, INFO=2, DEBUG=3
        self.model = DepthAnything3.from_pretrained(self.da3_ckpt)
        self.model.eval()
        model_size = get_model_size_mb(self.model)
        print(f"[DA3] Model size: {model_size:.2f} MB")

        device_num = find_available_gpu(model_size) # return integer of gpu id
        if device_num is not None:
            self.device = f"cuda:{device_num}"
        self.model = self.model.to(self.device)
        # DA3 api.py: "Device management (set by user)" - cache it so inference skips param scan
        self.model.device = torch.device(self.device)

    @staticmethod
    def _to_rgb(render_image):
        # [1, h, w] grayscale -> [3, h, w] rgb (luma weights, same as before)
        if render_image.shape[0] == 1:
            render_tmp = torch.zeros(3, render_image.shape[1], render_image.shape[2])
            render_tmp[0,:,:] = render_image[0,:,:] * 0.2989
            render_tmp[1,:,:] = render_image[0,:,:] * 0.5870
            render_tmp[2,:,:] = render_image[0,:,:] * 0.1140
            render_image = render_tmp
        return render_image

    def estimate_depth(self, render_image):
        if self.backend == "da3":
            return self._estimate_depth_da3(render_image)
        render_image = self._to_rgb(render_image) # [c, h, w] -> [3, h, w]
        render_image = single_image_preprocess(render_image, mode="crop")
        render_image = render_image.unsqueeze(0)

        render_image = render_image.to(self.device)

        with torch.no_grad():
            with torch.cuda.amp.autocast(dtype=self.dtype):
                predictions = self.model(render_image)
                depth = predictions['depth']
        return depth.squeeze(-1)

    def _estimate_depth_da3(self, render_image):
        # same 518-crop preprocessing as the vggt path, so depth_silog_loss stays drop-in
        render_image = self._to_rgb(render_image) # [3, h, w], cpu, in [0, 1]
        proc = single_image_preprocess(render_image, mode="crop") # [3, 518, w'] (w' multiple of 14)
        h, w = proc.shape[1:]

        # DA3 input processor assumes HxWxC uint8 RGB
        img_np = (proc.clamp(0.0, 1.0) * 255).to(torch.uint8).permute(1, 2, 0).cpu().numpy()

        # single-view, pose-free inference; longest side is already 518 -> no further resize inside
        # (autocast bf16/fp16 is handled internally by DepthAnything3.forward)
        with torch.no_grad():
            prediction = self.model.inference([img_np], process_res=518)
        depth = torch.from_numpy(prediction.depth[0].astype(np.float32)) # [h', w'] at processed res

        if depth.shape != (h, w):
            # resize in inverse depth space (DA3 official convention, _resize_2d inverse=True)
            inv = 1.0 / depth.clamp(min=1e-8)
            inv = torch.nn.functional.interpolate(inv[None, None], size=(h, w),
                                                  mode="bilinear", align_corners=False)[0, 0]
            depth = 1.0 / inv.clamp(min=1e-8)

        return depth[None].to(self.device) # [1, h, w]

    def depth_silog_loss(self, depth_gaussian, render_image, mask=None, lambd=1.0): # mask can direct use the event mask
        # depth_gaussian: [1,h,w], render_image: [c,h,w]; normalize backend depth ranks
        # (vggt [1,1,H,W] vs da3 [1,H,W]) to [1,H,W] for the bool-mask indexing below
        depth_vggt = self.estimate_depth(render_image)
        depth_vggt = depth_vggt.reshape(1, *depth_vggt.shape[-2:]).to(depth_gaussian.device)
        depth_gaussian = single_image_preprocess(depth_gaussian, mode="crop")
        if mask is not None and mask.dim() == 2:
            mask = mask[None] # single_image_preprocess expects [c, h, w]
        if mask is not None and mask.shape[-2:] != depth_gaussian.shape[-2:]:
            # mask comes at render resolution; depth_gaussian was cropped to 518,
            # so apply the identical crop/rescale to keep the indexing aligned
            mask = single_image_preprocess(mask.float(), mode="crop") > 0.5
        return self._silog(depth_gaussian, depth_vggt, mask, lambd)

    @staticmethod
    def _silog(pred, gt, mask=None, lambd=1.0):
        # pred: [1, h, w] rendered depth (carries grad); gt: [1, h, w] estimated depth (no grad)
        pred = torch.clamp(pred, min=1e-8)
        gt = torch.clamp(gt, min=1e-8)
        if mask is None:
            mask = torch.ones_like(pred, dtype=torch.bool)
        elif mask.shape != pred.shape:
            # (h, w) coverage mask vs (1, h, w) depth: bool indexing needs exact shapes
            mask = mask.reshape(pred.shape)
        # Calculate log differences for valid pixels
        log_diff = torch.log(pred[mask]) - torch.log(gt[mask])
        # Calculate variance
        num_pixels = torch.sum(mask).float()

        term1 = torch.sum(log_diff**2) / num_pixels
        term2 = (torch.sum(log_diff) / num_pixels)**2

        return term1 - lambd * term2

    def _w2c_from_cam(self, cam):
        # OpenCV w2c (x right, y down, z forward) - the same convention as the verified
        # projection model in utils/flow_utils.project_points_to_image (X_cam = R^T X + T),
        # graphics_utils.getWorld2View2 and getExtrinsicMatrix
        R = np.asarray(cam.R, dtype=np.float64)
        T = np.asarray(cam.T, dtype=np.float64)
        w2c = np.eye(4)
        w2c[:3, :3] = R.T
        w2c[:3, 3] = T
        return w2c.astype(np.float32)

    def estimate_depth_da3_multiview(self, images, cams, K, process_res=518):
        """Pose-conditioned DA3 depth for N frames with known GT poses.

        One inference call over ALL frames: DA3's camera encoder is fed the dataset's
        own extrinsics/intrinsics, and align_to_input_ext_scale=True puts the predicted
        depth in the exact metric scale of those poses - removing the per-frame scale
        ambiguity of the pose-free single-image path (ref: mono_4dgs run_da3_pose_conditioned).
        NOTE: the internal Umeyama alignment needs >= 3 non-collinear camera centers,
        so callers must pass at least 3 views (current pair + cached history renders).

        images: list of [c, h, w] torch in [0, 1] (cuda ok)
        cams:   matching list of cameras with .R/.T in the dataset's world frame
        K:      4x4 intrinsic (getIntrinsicMatrix layout) at the image resolution
        Returns a list of [1, h, w] float32 depths on self.device, one per frame
        """
        frames = []
        for img in images:
            img = self._to_rgb(img).detach().clamp(0.0, 1.0).cpu()
            frames.append((img * 255).to(torch.uint8).permute(1, 2, 0).numpy())
        exts = np.stack([self._w2c_from_cam(c) for c in cams], axis=0) # (N, 4, 4)
        K = K.detach().cpu().numpy() if torch.is_tensor(K) else np.asarray(K)
        ixts = np.tile(K[:3, :3].astype(np.float32)[None], (len(frames), 1, 1)) # (N, 3, 3)
        # InputProcessor resizes frames to process_res and adjusts intrinsics accordingly,
        # so frames are passed at their ORIGINAL resolution with the matching K
        with torch.no_grad():
            prediction = self.model.inference(frames, extrinsics=exts, intrinsics=ixts,
                                              align_to_input_ext_scale=True, process_res=process_res)
        H, W = images[0].shape[-2:]
        depths = []
        for d in prediction.depth: # (N, h', w') at processed resolution
            d = torch.from_numpy(np.asarray(d, dtype=np.float32))
            if d.shape != (H, W):
                # resize in inverse depth space (DA3 convention, cf. _resize_2d inverse=True)
                inv = 1.0 / d.clamp(min=1e-8)
                inv = torch.nn.functional.interpolate(inv[None, None], size=(H, W),
                                                      mode="bilinear", align_corners=False)[0, 0]
                d = 1.0 / inv.clamp(min=1e-8)
            depths.append(d[None].to(self.device))
        return depths

    def estimate_depth_da3_pair(self, images, cams, K, process_res=518):
        # kept for backward compatibility
        return self.estimate_depth_da3_multiview(images, cams, K, process_res)

    def depth_silog_loss_pose(self, depth_gaussian_before, depth_gaussian, image_before, image,
                              cam_before, cam, K, lambd=1.0, hist_images=None, hist_cams=None,
                              mask_before=None, mask=None):
        """Silog loss on BOTH frames of the event interval, with pose-conditioned DA3 depth.

        Compared to the pose-free single-frame depth_silog_loss, the gt depth here is
        metrically aligned to the known GT camera poses, so the log-domain comparison
        against the rendered depth is scale-consistent by construction.

        hist_images/hist_cams: cached renders of earlier iterations (with the poses
        re-evaluated from their saved timestamps). They are added to the DA3 batch so
        the internal Umeyama alignment gets >= 3 non-collinear camera centers; only the
        first two views (the current interval) contribute to the loss itself.
        With no history views (depth_history_maxlen=0) the pose-conditioned path is
        degenerate (Umeyama needs >= 3 centers), so it falls back to the original
        per-frame pose-free inference.
        """
        if self.backend != "da3" or hist_images is None or len(hist_images) == 0:
            # vggt has no pose-conditioned mode, and without history views the DA3
            # Umeyama alignment would crash: fall back per frame (original behavior)
            return 0.5 * (self.depth_silog_loss(depth_gaussian_before, image_before, mask=mask_before, lambd=lambd)
                          + self.depth_silog_loss(depth_gaussian, image, mask=mask, lambd=lambd))
        images = [image_before, image]
        cams = [cam_before, cam]
        if hist_images is not None and len(hist_images) > 0:
            images = images + list(hist_images)
            cams = cams + list(hist_cams)
        gts = self.estimate_depth_da3_multiview(images, cams, K)
        gt_before, gt = gts[0], gts[1]
        # gt is already back at the render resolution -> no single_image_preprocess needed;
        # rendered depths keep their autograd graph, gradients flow into both renders;
        # masks (gaussian coverage) exclude uncovered background pixels from the silog
        return 0.5 * (self._silog(depth_gaussian_before, gt_before, mask=mask_before, lambd=lambd)
                      + self._silog(depth_gaussian, gt, mask=mask, lambd=lambd))

def single_image_preprocess(tensor_image, mode="crop"):
    # modify from vggt.utils.load_fn.py
    # image: [c, h, w]
    target_size = 518
    h, w = tensor_image.shape[1], tensor_image.shape[2]

    if mode == "pad":
        if w >= h:
            new_width = target_size
            new_height = round(h * (new_width / w) / 14) * 14
        else:
            new_height = target_size
            new_width = round(w * (new_height / h) / 14) * 14
    else:
        new_width = target_size
        new_height = round(h * (new_width / w) / 14) * 14

    resize_img = torch.nn.functional.interpolate(tensor_image.unsqueeze(0), size=(new_height, new_width), 
                                                 mode="bilinear", align_corners=False).squeeze(0)
    
    if mode == "crop" and new_height > target_size:
        start_y = (new_height - target_size) // 2
        resize_img = resize_img[:, start_y : start_y + target_size, :]
    if mode == "pad":
        h_padding = target_size - resize_img.shape[1]
        w_padding = target_size - resize_img.shape[2]
        if h_padding > 0 or w_padding > 0:
            pad_top = h_padding // 2
            pad_bottom = h_padding - pad_top
            pad_left = w_padding // 2
            pad_right = w_padding - pad_left
            resize_img = torch.nn.functional.pad(
                resize_img, (pad_left, pad_right, pad_top, pad_bottom), 
                mode="constant", value=1.0)
            
    return resize_img

def get_model_size_mb(model: nn.Module):
    """
    The estimated size of the model's parameters in MB.
    """
    param_size = 0
    for param in model.parameters():
        param_size += param.nelement() * param.element_size()
    # Return size in megabytes
    return param_size / 1024**2

def find_available_gpu(required_mb: float, headroom_mb: int = 1024 * 3):
    """
    Finds the first available GPU that has enough memory.

    Args:
        required_mb: The amount of memory the user wants to allocate in MB.
        headroom_mb: A safety margin in MB to leave free.

    Returns:
        An integer representing the GPU index (e.g., 0, 1) if found, otherwise None.
    """
    if not torch.cuda.is_available():
        print("[ERROR] CUDA is not available on this system.")
        return None

    num_gpus = torch.cuda.device_count()
    if num_gpus == 0:
        print("[ERROR] No CUDA GPUs were found.")
        return None

    print(f"[INFO] Checking {num_gpus} GPU(s) for {required_mb + headroom_mb:.2f} MB of free space...")
    
    for gpu_id in range(num_gpus):
        device = f"cuda:{gpu_id}"
        free_mem_bytes, _ = torch.cuda.mem_get_info(device)
        free_mem_mb = free_mem_bytes / 1024**2
        
        if free_mem_mb > (required_mb + headroom_mb):
            print(f"[SUCCESS] Found suitable device: {device} ({free_mem_mb:.2f} MB free).")
            return gpu_id
        else:
            print(f"[INFO] Skipping {device}: Not enough memory ({free_mem_mb:.2f} MB free).")
            
    print(f"[FAIL] No GPU found with at least {required_mb + headroom_mb:.2f} MB free.")
    return None