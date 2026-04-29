"""
Image utilities — file validation, DICOM support, format detection.
"""
import os
import numpy as np

# Magic bytes for file type validation
MAGIC_BYTES = {
    "jpg": [b"\xff\xd8\xff"],
    "png": [b"\x89PNG"],
    "dicom": [b"DICM"],  # DICOM magic at offset 128
    "h5": [b"\x89HDF"],
}

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "dcm", "dicom", "h5"}


def extract_h5_image(file_path):
    """
    Extract image from H5 file and convert to viewable format (0-255 range).
    
    Returns:
        numpy array of shape (H, W) with values 0-255, or None if extraction fails
    """
    try:
        import h5py
        with h5py.File(file_path, 'r') as f:
            # Try common dataset names
            dataset_names = ['image', 'mri', 'data', 'img', 'array', 'volume']
            image_data = None
            
            for name in dataset_names:
                if name in f:
                    image_data = f[name][()]
                    break
            
            # If no common name found, try to get the first dataset
            if image_data is None:
                if len(f.keys()) > 0:
                    first_key = list(f.keys())[0]
                    image_data = f[first_key][()]
                else:
                    return None
            
            if image_data is None or image_data.size == 0:
                return None
            
            # Handle multi-channel: take first channel
            if image_data.ndim >= 3 and image_data.shape[-1] >= 1:
                image_data = image_data[:, :, 0]
            
            # Convert to float
            image_data = image_data.astype(np.float32)
            
            # Normalize to 0-255 for display
            min_val = np.min(image_data)
            max_val = np.max(image_data)
            
            if max_val > min_val:
                normalized = ((image_data - min_val) / (max_val - min_val)) * 255
            else:
                normalized = np.zeros_like(image_data) + 128
            
            return normalized.astype(np.uint8)
    except Exception as e:
        print(f"Error extracting H5 image: {type(e).__name__}: {e}")
        return None


def validate_file_type(file_path: str) -> str:
    """
    Validate file by checking magic bytes (not just extension).

    Returns:
        str: detected file type ('jpg', 'png', 'dicom', 'h5') or raises ValueError
    """
    if not os.path.exists(file_path):
        raise ValueError("File does not exist")

    with open(file_path, "rb") as f:
        header = f.read(132)  # Read enough for DICOM check

    # Check DICOM (magic bytes at offset 128)
    if len(header) >= 132 and header[128:132] == b"DICM":
        return "dicom"

    # Check JPG
    if header[:3] == b"\xff\xd8\xff":
        return "jpg"

    # Check PNG
    if header[:4] == b"\x89PNG":
        return "png"
        
    # Check HDF5
    if header[:4] == b"\x89HDF":
        return "h5"

    raise ValueError("Invalid file type. Only JPG, PNG, DICOM, and H5 files are allowed.")


def allowed_file(filename: str) -> bool:
    """Check if filename has an allowed extension."""
    if "." not in filename:
        return False
    ext = filename.rsplit(".", 1)[1].lower()
    return ext in ALLOWED_EXTENSIONS


def get_file_format_label(filename: str) -> str:
    """Get a display-friendly format label for a file."""
    if "." not in filename:
        return "Unknown"
    ext = filename.rsplit(".", 1)[1].lower()
    format_map = {
        "jpg": "JPG",
        "jpeg": "JPG",
        "png": "PNG",
        "dcm": "DICOM",
        "dicom": "DICOM",
        "h5": "HDF5",
    }
    return format_map.get(ext, ext.upper())


def get_file_size_display(size_bytes: int) -> str:
    """Convert bytes to human-readable size."""
    if size_bytes < 1024:
        return f"{size_bytes} B"
    elif size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f} KB"
    else:
        return f"{size_bytes / (1024 * 1024):.1f} MB"
