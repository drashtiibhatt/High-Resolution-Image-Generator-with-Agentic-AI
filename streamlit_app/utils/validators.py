"""
Validation utilities for the Streamlit app
"""
from PIL import Image
import io
from typing import Tuple, Optional


SUPPORTED_FORMATS = ['PNG', 'JPEG', 'JPG', 'TIFF', 'TIF', 'BMP', 'DICOM', 'DCM']
MAX_FILE_SIZE_MB = 50
MIN_IMAGE_SIZE = (50, 50)
MAX_IMAGE_SIZE = (10000, 10000)


def validate_image_file(uploaded_file) -> Tuple[bool, Optional[str]]:
    """
    Validate uploaded image file
    Returns: (is_valid, error_message)
    """
    if uploaded_file is None:
        return False, "No file uploaded"

    # Check file size
    file_size_mb = uploaded_file.size / (1024 * 1024)
    if file_size_mb > MAX_FILE_SIZE_MB:
        return False, f"File size ({file_size_mb:.1f} MB) exceeds maximum allowed size ({MAX_FILE_SIZE_MB} MB)"

    # Check file format
    file_extension = uploaded_file.name.split('.')[-1].upper()
    if file_extension not in SUPPORTED_FORMATS:
        return False, f"Unsupported file format: {file_extension}. Supported formats: {', '.join(SUPPORTED_FORMATS)}"

    try:
        # Try to open image
        image = Image.open(uploaded_file)
        width, height = image.size

        # Check dimensions
        if width < MIN_IMAGE_SIZE[0] or height < MIN_IMAGE_SIZE[1]:
            return False, f"Image too small. Minimum size: {MIN_IMAGE_SIZE[0]}×{MIN_IMAGE_SIZE[1]} pixels"

        if width > MAX_IMAGE_SIZE[0] or height > MAX_IMAGE_SIZE[1]:
            return False, f"Image too large. Maximum size: {MAX_IMAGE_SIZE[0]}×{MAX_IMAGE_SIZE[1]} pixels"

        return True, None

    except Exception as e:
        return False, f"Error reading image: {str(e)}"


def validate_batch_files(uploaded_files, max_batch_size: int = 100) -> Tuple[bool, Optional[str], list]:
    """
    Validate batch of uploaded files
    Returns: (is_valid, error_message, valid_files)
    """
    if not uploaded_files:
        return False, "No files uploaded", []

    if len(uploaded_files) > max_batch_size:
        return False, f"Too many files. Maximum batch size: {max_batch_size}", []

    valid_files = []
    invalid_files = []

    for file in uploaded_files:
        is_valid, error = validate_image_file(file)
        if is_valid:
            valid_files.append(file)
        else:
            invalid_files.append((file.name, error))

    if not valid_files:
        return False, "No valid images found in upload", []

    if invalid_files:
        error_msg = f"Some files were invalid:\n" + "\n".join([f"- {name}: {err}" for name, err in invalid_files[:5]])
        if len(invalid_files) > 5:
            error_msg += f"\n... and {len(invalid_files) - 5} more"
        return True, error_msg, valid_files

    return True, None, valid_files


def validate_domain(domain: str) -> bool:
    """Validate domain selection"""
    return domain in ['art', 'medical', 'satellite']


def validate_query(query: str, min_length: int = 3, max_length: int = 500) -> Tuple[bool, Optional[str]]:
    """Validate query string"""
    if not query or not query.strip():
        return False, "Query cannot be empty"

    query = query.strip()

    if len(query) < min_length:
        return False, f"Query too short. Minimum {min_length} characters required"

    if len(query) > max_length:
        return False, f"Query too long. Maximum {max_length} characters allowed"

    return True, None


def get_image_info(image: Image.Image) -> dict:
    """Get detailed image information"""
    return {
        'format': image.format,
        'mode': image.mode,
        'size': image.size,
        'width': image.width,
        'height': image.height,
        'megapixels': (image.width * image.height) / 1_000_000
    }
