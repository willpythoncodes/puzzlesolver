"""Synthetic jigsaw puzzle dataset generator.

Generates realistic jigsaw puzzle test images by:
1. Calling ComfyUI to generate source images
2. Cutting them with Bézier-curve piece shapes
3. Scattering pieces on dark backgrounds to simulate phone photos
"""

__version__ = "1.0.0"
