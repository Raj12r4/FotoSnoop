import os
from io import BytesIO
from PIL import Image, ImageDraw, ImageFilter
import random
import numpy as np

def generate_images():
    os.makedirs('test_images', exist_ok=True)
    
    # ── 1. Authentic image ─────────────────────────────────────
    # A single-compression JPEG with uniform compression history.
    img_auth = Image.new('RGB', (800, 600), color=(240, 240, 240))
    d = ImageDraw.Draw(img_auth)
    # Draw detailed content (gradients + shapes give realistic ELA)
    for y in range(600):
        for x in range(800):
            r = int(200 + 40 * np.sin(x / 50.0))
            g = int(210 + 30 * np.cos(y / 40.0))
            b = int(220 + 20 * np.sin((x + y) / 60.0))
            img_auth.putpixel((x, y), (r, g, b))
    d = ImageDraw.Draw(img_auth)
    d.rectangle([100, 100, 700, 500], fill=(200, 220, 240), outline=(100, 120, 140), width=4)
    d.ellipse([300, 200, 500, 400], fill=(255, 180, 180), outline=(200, 100, 100), width=4)
    
    # Single save at Q95 — uniform compression across the image
    img_auth.save('test_images/authentic.jpg', 'JPEG', quality=95)
    print("Created test_images/authentic.jpg")
    
    # ── 2. Forged image (spliced patch with different compression) ──
    # The key: paste a patch that has been JPEG-compressed at a very
    # different quality level. When saved together, the ELA will show
    # the patch region differently from the background.
    
    # Start with the same base, saved and re-loaded at Q95
    buf_base = BytesIO()
    img_auth.save(buf_base, 'JPEG', quality=95)
    buf_base.seek(0)
    base = Image.open(buf_base).convert('RGB')
    
    # Create a rich-content patch
    patch_w, patch_h = 250, 200
    patch = Image.new('RGB', (patch_w, patch_h))
    for y in range(patch_h):
        for x in range(patch_w):
            patch.putpixel((x, y), (
                (x * 3 + 50) % 256,
                (y * 2 + 100) % 256,
                ((x + y) * 2) % 256
            ))
    dp = ImageDraw.Draw(patch)
    dp.rectangle([15, 15, patch_w-15, patch_h-15], fill=(0, 200, 100), outline=(255, 50, 50), width=5)
    dp.ellipse([40, 40, patch_w-40, patch_h-40], fill=(255, 255, 0), outline=(0, 0, 200), width=3)
    
    # Compress patch at very low quality → creates heavy JPEG artifacts
    buf_patch = BytesIO()
    patch.save(buf_patch, 'JPEG', quality=15)
    buf_patch.seek(0)
    compressed_patch = Image.open(buf_patch).convert('RGB')
    
    # Paste the heavily-compressed patch into the high-quality base
    forged = base.copy()
    forged.paste(compressed_patch, (250, 180))
    
    # Save at Q90 (slightly different from the Q95 base — this preserves
    # more of the compression-level mismatch in the ELA)
    forged.save('test_images/forged.jpg', 'JPEG', quality=90)
    print("Created test_images/forged.jpg")

if __name__ == '__main__':
    generate_images()
