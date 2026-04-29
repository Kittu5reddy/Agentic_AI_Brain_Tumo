"""
CV Agent — U-Net inference + segmentation.
Loads best_unet_v3.pth, runs inference on MRI images (JPG/PNG/DICOM),
produces binary mask, overlay, and computes tumor statistics.
"""
import os
import time
import numpy as np
import cv2
import torch
import torch.nn as nn
from PIL import Image

# ---------------------------------------------------------------------------
# UNet architecture 
# ---------------------------------------------------------------------------

def conv_block(in_c, out_c):
    return nn.Sequential(
        nn.Conv2d(in_c, out_c, 3, padding=1),
        nn.BatchNorm2d(out_c),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_c, out_c, 3, padding=1),
        nn.BatchNorm2d(out_c),
        nn.ReLU(inplace=True),
    )


class UNet(nn.Module):
    def __init__(self, in_channels=1):
        super().__init__()
        self.e1 = conv_block(in_channels, 64)
        self.e2 = conv_block(64, 128)
        self.e3 = conv_block(128, 256)
        self.pool = nn.MaxPool2d(2)
        self.b = conv_block(256, 512)
        self.u3 = nn.ConvTranspose2d(512, 256, 2, 2)
        self.d3 = conv_block(512, 256)
        self.u2 = nn.ConvTranspose2d(256, 128, 2, 2)
        self.d2 = conv_block(256, 128)
        self.u1 = nn.ConvTranspose2d(128, 64, 2, 2)
        self.d1 = conv_block(128, 64)
        self.out = nn.Conv2d(64, 1, 1)

    def forward(self, x):
        e1 = self.e1(x)
        e2 = self.e2(self.pool(e1))
        e3 = self.e3(self.pool(e2))
        b = self.b(self.pool(e3))
        d3 = self.d3(torch.cat([self.u3(b), e3], 1))
        d2 = self.d2(torch.cat([self.u2(d3), e2], 1))
        d1 = self.d1(torch.cat([self.u1(d2), e1], 1))
        return self.out(d1)


# ---------------------------------------------------------------------------
# Global model instance (loaded once)
# ---------------------------------------------------------------------------
_model = None
_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model(model_path: str):
    """Load the U-Net model from a checkpoint file."""
    global _model
    if _model is not None:
        return _model

    _model = UNet(in_channels=1).to(_device)
    checkpoint = torch.load(model_path, map_location=_device, weights_only=False)
    _model.load_state_dict(checkpoint["model"])
    _model.eval()
    print(f"[CV Agent] Model loaded from {model_path} (epoch {checkpoint.get('epoch', '?')})")
    return _model


def _load_image(file_path: str) -> np.ndarray:
    """
    Load an image file (JPG, PNG, DICOM, or H5) and return a 2D grayscale numpy array.
    """
    ext = os.path.splitext(file_path)[1].lower()

    if ext == ".h5":
        try:
            import h5py
            with h5py.File(file_path, "r") as f:
                if "image" in f:
                    image = f["image"][()]
                    if image.ndim >= 3 and image.shape[-1] >= 1:
                        pixel_array = image[:, :, 0].astype(np.float32)
                    else:
                        pixel_array = image.astype(np.float32)
                    return pixel_array
                else:
                    raise ValueError("HDF5 file missing 'image' dataset")
        except Exception as e:
            raise ValueError(f"Error reading H5 file: {e}")
    elif ext in (".dcm", ".dicom"):
        try:
            import pydicom
            ds = pydicom.dcmread(file_path)
            pixel_array = ds.pixel_array.astype(np.float32)
            # If multi-channel, take first channel (FLAIR)
            if pixel_array.ndim == 3:
                pixel_array = pixel_array[:, :, 0]
            return pixel_array
        except Exception as e:
            raise ValueError(f"Error reading DICOM file: {e}")
    else:
        # JPG / PNG
        img = Image.open(file_path).convert("L")  # grayscale
        return np.array(img, dtype=np.float32)


def run_inference(file_path: str, model_path: str, upload_folder: str, analysis_id: int) -> dict:
    """
    Run the full CV Agent pipeline:
    1. Load & preprocess image
    2. Run U-Net inference
    3. Generate mask & overlay
    4. Compute tumor statistics
    Returns a dict with all computed fields.
    """
    start_time = time.time()

    # Load model
    model = load_model(model_path)

    # Load image
    raw_img = _load_image(file_path)

    # Resize to 256×256
    img_resized = cv2.resize(raw_img, (256, 256), interpolation=cv2.INTER_LINEAR)

    # Normalize (mean/std)
    mean = img_resized.mean()
    std = img_resized.std() + 1e-5
    img_normalized = (img_resized - mean) / std

    # Convert to tensor: (1, 1, 256, 256)
    tensor_input = torch.tensor(img_normalized, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(_device)

    # Inference
    with torch.no_grad():
        logits = model(tensor_input)
        probs = torch.sigmoid(logits)  # (1, 1, 256, 256)

    # Binary mask with adaptive threshold (0.3 is more sensitive than 0.5)
    # Lower threshold catches smaller/fainter tumors
    DETECTION_THRESHOLD = 0.3
    prob_np = probs.squeeze().cpu().numpy()  # (256, 256)
    binary_mask = (prob_np > DETECTION_THRESHOLD).astype(np.uint8)
    
    # Apply morphological operations to clean up the mask
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel, iterations=1)
    binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, kernel, iterations=1)

    # ── Compute statistics ───────────────────────────────────────────
    total_pixels = binary_mask.shape[0] * binary_mask.shape[1]
    tumor_area_pixels = int(binary_mask.sum())
    tumor_detected = bool(binary_mask.max() > 0)
    tumor_area_percent = round((tumor_area_pixels / total_pixels) * 100, 4)

    # Confidence: mean probability in tumor region (higher threshold for confidence)
    if tumor_detected:
        high_confidence_mask = (prob_np > 0.5).astype(np.uint8)
        if np.any(high_confidence_mask):
            confidence_score = round(float(prob_np[high_confidence_mask > 0].mean()), 4)
        else:
            confidence_score = round(float(prob_np[binary_mask > 0].mean()), 4)
    else:
        confidence_score = 0.0

    # ── Save images ──────────────────────────────────────────────────
    analysis_dir = os.path.join(upload_folder, f"analysis_{analysis_id}")
    os.makedirs(analysis_dir, exist_ok=True)

    # 1. Original (resized, grayscale) — normalize to 0-255 for display
    original_path = os.path.join(analysis_dir, "original.png")
    # Properly normalize the image to 0-255 range
    img_min = img_resized.min()
    img_max = img_resized.max()
    if img_max > img_min:
        img_normalized = ((img_resized - img_min) / (img_max - img_min)) * 255
    else:
        img_normalized = np.ones_like(img_resized) * 128
    cv2.imwrite(original_path, img_normalized.astype(np.uint8))

    # 2. Mask (grayscale)
    mask_path = os.path.join(analysis_dir, "mask.png")
    cv2.imwrite(mask_path, (binary_mask * 255).astype(np.uint8))

    # 3. Overlay (original + red mask at 40% alpha)
    # Convert grayscale original to BGR for overlay using the properly normalized image
    original_bgr = cv2.cvtColor(img_normalized.astype(np.uint8), cv2.COLOR_GRAY2BGR)

    overlay = original_bgr.copy()
    # Red mask overlay
    red_mask = np.zeros_like(overlay)
    red_mask[:, :, 2] = binary_mask * 255  # Red channel
    alpha = 0.4
    overlay = cv2.addWeighted(overlay, 1.0, red_mask, alpha, 0)

    overlay_path = os.path.join(analysis_dir, "overlay.png")
    cv2.imwrite(overlay_path, overlay)

    # Also copy the original raw file (H5 or image) for preview
    import shutil
    try:
        raw_file_ext = os.path.splitext(file_path)[1]
        raw_copy_path = os.path.join(analysis_dir, f"raw_input{raw_file_ext}")
        shutil.copy2(file_path, raw_copy_path)
    except Exception as e:
        print(f"[CV Agent] Warning: Could not copy raw file: {e}")

    processing_time = round(time.time() - start_time, 2)

    # Return relative paths for DB storage (relative to static/)
    rel_dir = f"uploads/analysis_{analysis_id}"

    return {
        "tumor_detected": tumor_detected,
        "tumor_area_pixels": tumor_area_pixels,
        "tumor_area_percent": tumor_area_percent,
        "confidence_score": confidence_score,
        "original_image_path": f"{rel_dir}/original.png",
        "mask_image_path": f"{rel_dir}/mask.png",
        "overlay_image_path": f"{rel_dir}/overlay.png",
        "processing_time_seconds": processing_time,
    }
