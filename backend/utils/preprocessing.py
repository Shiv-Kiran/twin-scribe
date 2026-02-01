
import cv2
import numpy as np
from skimage.morphology import skeletonize

def binarize_image(image_path: str) -> np.ndarray:
    """
    Reads an image, converts to grayscale, and applies Otsu's thresholding.
    Returns a binary image where 1 is the stroke and 0 is the background.
    """
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Could not read image at {image_path}")

    # Invert if the image is white background (common in handwriting)
    # We want strokes to be white (255) and background black (0) for processing
    # A simple heuristic: if mean pixels > 127, it's likely white background
    if np.mean(img) > 127:
        img = cv2.bitwise_not(img)

    # Otsu's thresholding
    _, binary = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    return binary

def thin_image(binary_img: np.ndarray) -> np.ndarray:
    """
    Reduces the strokes to 1-pixel width using Scikit-Image's skeletonize.
    Input must be a binary image (0 or 255).
    """
    # Skeletonize expects boolean or 0/1, so we normalize
    bool_img = binary_img > 0
    skeleton = skeletonize(bool_img, method='lee') # 'lee' is often good for vectorization
    
    # Convert back to uint8 (0 or 255)
    return (skeleton * 255).astype(np.uint8)
