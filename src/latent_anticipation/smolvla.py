"""Vision-side boundary for LeRobot 0.4.4. Requires an already loaded policy."""
import torch


@torch.inference_mode()
def extract_tokens(policy, batch, cameras):
    """Return concatenated unscaled connector tokens and per-camera token counts."""
    present = tuple(key for key in policy.config.image_features if key in batch)
    if present != tuple(cameras) or not present:
        raise ValueError("camera order or availability differs from cache schema")
    policy.eval()
    images, masks = policy.prepare_images(batch)
    if len(images) != len(cameras) or not all(mask.all() for mask in masks):
        raise ValueError("this cache format requires fixed, valid camera views")
    encoder = policy.model.vlm_with_expert
    views = [encoder.embed_image(image) for image in images]
    return torch.cat(views, dim=1), tuple(view.shape[1] for view in views)
