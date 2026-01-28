import torch
import torch.nn.functional as F
from typing import Tuple

def crop_masked_and_resize(images: torch.Tensor,
                           masks: torch.Tensor,
                           out_size: int = 64,
                           interp_mode: str = "bilinear") -> torch.Tensor:
    """
    Multiply image by mask (broadcast mask across channels), crop a square patch around
    mask active area from the masked image, resize the crop to (out_size, out_size),
    and return a batched tensor of resized patches.

    Args:
        images: Tensor of shape (B, C, H, W)
        masks:  Tensor of shape (B, 1, H, W) or (B, H, W). Non-zero entries are active.
        out_size: desired output spatial size (default 64)
        interp_mode: interpolation mode passed to F.interpolate (default 'bilinear').

    Returns:
        Tensor of shape (N, C, out_size, out_size), dtype same as input images,
        device same as input images. N equals number of masks with active pixels
        (should be B given your guarantee).
    """
    if images.dim() != 4:
        raise ValueError("images must have shape (B, C, H, W)")
    B, C, H, W = images.shape

    # normalize mask shape to (B, H, W)
    if masks.dim() == 4 and masks.size(1) == 1:
        masks_proc = masks[:, 0]
    elif masks.dim() == 3:
        masks_proc = masks
    else:
        raise ValueError("masks must be shape (B,1,H,W) or (B,H,W)")

    device = images.device
    orig_dtype = images.dtype

    masked_images = images * masks_proc.unsqueeze(1).to(device=device, dtype=orig_dtype)  # (B,C,H,W)

    resized_list = []
    for i in range(B):
        mask_i = masks_proc[i].to(device=device)
        ys, xs = torch.nonzero(mask_i, as_tuple=True)
        if ys.numel() == 0:
            raise ValueError(f"Mask at index {i} has no active pixels (precondition violated).")

        # bounding box (inclusive)
        y_min = int(ys.min().item()); y_max = int(ys.max().item())
        x_min = int(xs.min().item()); x_max = int(xs.max().item())

        h_span = (y_max - y_min) + 1
        w_span = (x_max - x_min) + 1
        patch_size = int(max(h_span, w_span))

        center_y = (y_min + y_max) // 2
        center_x = (x_min + x_max) // 2

        half_before = (patch_size - 1) // 2
        y1 = center_y - half_before
        x1 = center_x - half_before
        y2 = y1 + patch_size  # exclusive
        x2 = x1 + patch_size

        # adjust to fit inside image
        if y1 < 0:
            y2 += -y1; y1 = 0
        if x1 < 0:
            x2 += -x1; x1 = 0
        if y2 > H:
            diff = y2 - H
            y1 -= diff; y2 = H
            if y1 < 0: y1 = 0
        if x2 > W:
            diff = x2 - W
            x1 -= diff; x2 = W
            if x1 < 0: x1 = 0

        y1, y2, x1, x2 = int(y1), int(y2), int(x1), int(x2)

        # crop masked image
        cropped = masked_images[i:i+1, :, y1:y2, x1:x2]  # (1, C, ph, pw)

        # convert to float32 for interpolation
        cropped_f = cropped.to(dtype=torch.float32)

        # interpolate; align_corners only valid for certain modes
        if interp_mode in ("linear", "bilinear", "bicubic", "trilinear"):
            resized_f = F.interpolate(cropped_f, size=(out_size, out_size),
                                      mode=interp_mode, align_corners=False)
        else:
            resized_f = F.interpolate(cropped_f, size=(out_size, out_size),
                                      mode=interp_mode)

        # convert back to original dtype (if integer this will quantize)
        resized = resized_f.to(dtype=orig_dtype, device=device)
        resized_list.append(resized)

    # concatenate into (N, C, out_size, out_size)
    result = torch.cat(resized_list, dim=0)
    return result