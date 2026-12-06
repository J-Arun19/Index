import cv2
import torch
import numpy as np
from typing import Optional, Dict, Any, Tuple
from backend.forensics.forensic_analyzers import crop_to_base64_jpeg
from backend.utils.logger import setup_logger

logger = setup_logger("GradCAMVisualizer")


class GradCAMVisualizer:
    """
    Computes genuine Gradient-weighted Class Activation Mapping (Grad-CAM)
    on deep convolutional neural networks (Xception or ResNet-18).
    
    Generates class-activation heatmaps that highlight which spatial regions
    in the face crop most strongly influenced the network's prediction.
    
    Note: Model attention visualizations highlight internal feature focus;
    they visualize neural perception, NOT standalone physical proof of manipulation.
    """

    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module, device: str = "cpu"):
        self.model = model
        self.target_layer = target_layer
        self.device = device
        self.features = []
        self.gradients = []
        self._hook_handles = []

    def _register_hooks(self):
        self._clear_hooks()
        self.features = []
        self.gradients = []

        def forward_hook(module, input, output):
            self.features.append(output)

        def backward_hook(module, grad_in, grad_out):
            self.gradients.append(grad_out[0])

        h_f = self.target_layer.register_forward_hook(forward_hook)
        h_b = self.target_layer.register_full_backward_hook(backward_hook)
        self._hook_handles = [h_f, h_b]

    def _clear_hooks(self):
        for h in self._hook_handles:
            try:
                h.remove()
            except Exception:
                pass
        self._hook_handles = []

    def generate_cam(
        self,
        input_tensor: torch.Tensor,
        original_crop_bgr: np.ndarray,
        target_class: int = 1,  # 1 = FAKE / MANIPULATED
    ) -> Optional[Dict[str, Any]]:
        """
        Executes forward + backward pass to generate Grad-CAM heatmap overlay.
        Args:
            input_tensor: (1, 3, H, W) normalized model input tensor.
            original_crop_bgr: (H, W, 3) BGR image of the face crop.
            target_class: Index of target class (default: 1 for FAKE).
        Returns:
            Dict with heatmap data URL, peak activation region, and attention summary.
        """
        if original_crop_bgr is None or original_crop_bgr.size == 0:
            return None

        orig_h, orig_w = original_crop_bgr.shape[:2]
        if orig_h == 0 or orig_w == 0:
            return None

        try:
            self._register_hooks()
            
            # Ensure input requires gradient
            t = input_tensor.clone().detach().to(self.device).requires_grad_(True)
            output = self.model(t)
            
            if torch.is_tensor(output):
                logits = output
            elif isinstance(output, dict) and "logits" in output:
                logits = output["logits"]
            else:
                self._clear_hooks()
                return None

            if logits.ndim < 2 or logits.shape[1] <= target_class:
                self._clear_hooks()
                return None

            target_score = logits[0, target_class]
            
            # Zero grads & backward
            self.model.zero_grad()
            target_score.backward(retain_graph=False)

            if not self.features or not self.gradients:
                self._clear_hooks()
                return None

            f_map = self.features[0]  # (1, C, h, w)
            grads = self.gradients[0]  # (1, C, h, w)

            # Global average pooling of gradients: alpha_k = mean(grads_k)
            weights = grads.mean(dim=(2, 3), keepdim=True)  # (1, C, 1, 1)

            # Linear combination: sum(alpha_k * f_map_k)
            cam = torch.relu((weights * f_map).sum(dim=1)).squeeze().detach().cpu().numpy()

            # Normalize to [0, 1]
            cam_min, cam_max = cam.min(), cam.max()
            if cam_max > cam_min:
                cam_norm = (cam - cam_min) / (cam_max - cam_min)
            else:
                cam_norm = np.zeros_like(cam)

            # Resize heatmap to match original crop dimensions
            cam_resized = cv2.resize(cam_norm, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
            heatmap_uint8 = np.uint8(255 * cam_resized)
            heatmap_bgr = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)

            # Blend with original crop: 60% original image, 40% heatmap
            overlay_bgr = cv2.addWeighted(original_crop_bgr, 0.60, heatmap_bgr, 0.40, 0)

            # Identify peak activation region within the face (eyes, midface, mouth, boundary)
            peak_y, peak_x = np.unravel_index(np.argmax(cam_resized), cam_resized.shape)
            rel_y = peak_y / float(orig_h)
            rel_x = peak_x / float(orig_w)

            if rel_y < 0.30:
                peak_region = "Upper Face (Forehead & Hairline)"
            elif 0.30 <= rel_y < 0.55:
                peak_region = "Mid-Face (Ocular & Nasal Region)"
            elif 0.55 <= rel_y < 0.80:
                peak_region = "Lower Face (Oral & Vermilion Border)"
            else:
                peak_region = "Facial Perimeter / Jawline Boundary"

            overlay_data_url = crop_to_base64_jpeg(overlay_bgr, max_dim=240, quality=85)

            return {
                "available": True,
                "overlay_data_url": overlay_data_url,
                "peak_activation_region": peak_region,
                "peak_coordinates": [int(peak_x), int(peak_y)],
                "max_activation": round(float(cam_max), 4),
                "summary": (
                    f"Model spatial attention peaked in the {peak_region}. "
                    "Notice: Attention highlights internal neural representations, not direct physical proof of manipulation."
                ),
            }
        except Exception as e:
            logger.warning(f"GradCAM generation failed: {e}")
            return None
        finally:
            self._clear_hooks()
            self.features = []
            self.gradients = []
            try:
                self.model.zero_grad(set_to_none=True)
            except Exception:
                pass
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

