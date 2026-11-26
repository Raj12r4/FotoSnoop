"""
FotoSnoop Forgery Detection Engine
===================================
Multi-signal forensic ensemble that combines 5 independent detection
techniques to classify images as authentic or manipulated.

Signals:
  1. Multi-Quality ELA Sweep   — compression inconsistency across quality levels
  2. Noise Inconsistency       — local noise variance differences across regions
  3. JPEG Block Artifact Grid  — 8×8 DCT block boundary misalignment
  4. Color Channel Correlation  — RGB inter-channel correlation consistency
  5. Metadata Forensics         — EXIF/software anomalies
"""

import os
from io import BytesIO
from PIL import Image, ImageChops, ImageEnhance, ImageFilter
import exifread
import json
import numpy as np

# Safely import TensorFlow to handle environments without it
try:
    import tensorflow as tf
    from tensorflow.keras.models import load_model
    HAS_TENSORFLOW = True
except ImportError:
    HAS_TENSORFLOW = False

MODEL_PATH = os.path.join(os.path.dirname(__file__), 'trained_model.h5')
_model = None

# ELA parameters — MUST match train_model.py exactly
ELA_QUALITY = 90
ELA_BRIGHTNESS = 5.0


def get_model():
    global _model
    if not HAS_TENSORFLOW:
        return None
    if _model is None:
        try:
            if os.path.exists(MODEL_PATH) and os.path.getsize(MODEL_PATH) > 1024:
                _model = load_model(MODEL_PATH)
            else:
                pass  # Will use multi-signal heuristic
        except Exception as e:
            print(f"Error loading model: {e}")
    return _model


def _ensure_jpeg(image_path):
    """
    Load an image and ensure it has been through JPEG compression.
    Non-JPEG formats (PNG, WEBP) are converted through JPEG first so
    that ELA compares two JPEG-compressed versions.
    """
    original = Image.open(image_path).convert('RGB')
    try:
        probe = Image.open(image_path)
        fmt = probe.format
    except Exception:
        fmt = None

    if fmt == 'JPEG':
        return original

    buf = BytesIO()
    original.save(buf, 'JPEG', quality=95)
    buf.seek(0)
    return Image.open(buf).convert('RGB')


# ═══════════════════════════════════════════════════════════════
# Signal 1: Multi-Quality ELA Sweep
# ═══════════════════════════════════════════════════════════════

def _compute_ela_at_quality(image, quality):
    """Compute raw ELA difference at a specific JPEG quality level."""
    buf = BytesIO()
    image.save(buf, 'JPEG', quality=quality)
    buf.seek(0)
    compressed = Image.open(buf).convert('RGB')
    return ImageChops.difference(image, compressed)


def perform_ela(image_path, quality=ELA_QUALITY):
    """
    Generates the visible ELA image for the UI.
    Uses in-memory JPEG compression (matching training pipeline).
    """
    original = _ensure_jpeg(image_path)

    buf = BytesIO()
    original.save(buf, 'JPEG', quality=quality)
    buf.seek(0)
    compressed = Image.open(buf).convert('RGB')

    ela_image = ImageChops.difference(original, compressed)
    ela_image = ImageEnhance.Brightness(ela_image).enhance(ELA_BRIGHTNESS)

    directory, filename = os.path.split(image_path)
    base, _ = os.path.splitext(filename)
    ela_filename = f"ela_{base}.jpg"
    ela_path = os.path.join(directory, ela_filename)
    ela_image.save(ela_path, 'JPEG', quality=95)

    return ela_filename, ela_image


def _signal_multi_ela(image):
    """
    Sweep ELA across multiple JPEG quality levels and measure how
    different regions respond.

    Authentic images show uniform ELA at every quality level.
    Manipulated images show inconsistent responses — some regions
    change much more at certain quality levels (revealing their
    original compression quality).

    Returns a score in [0.0, 1.0] — higher = more suspicious.
    """
    qualities = [70, 80, 90, 95]
    block_size = 32
    h_img, w_img = image.size[1], image.size[0]  # PIL uses (w, h)

    # Collect per-block ELA means at each quality level
    block_profiles = {}  # (bx, by) → [mean_q70, mean_q80, mean_q90, mean_q95]

    for q in qualities:
        ela = _compute_ela_at_quality(image, q)
        ela_arr = np.array(ela.convert('L'), dtype=np.float64)
        h, w = ela_arr.shape

        for by in range(0, h - block_size + 1, block_size):
            for bx in range(0, w - block_size + 1, block_size):
                block = ela_arr[by:by + block_size, bx:bx + block_size]
                key = (bx // block_size, by // block_size)
                if key not in block_profiles:
                    block_profiles[key] = []
                block_profiles[key].append(float(np.mean(block)))

    if len(block_profiles) < 4:
        return 0.0

    # Normalize each block's profile to make them comparable
    profiles = np.array(list(block_profiles.values()))  # shape: (n_blocks, n_qualities)

    # Compute how much each block deviates from the image-wide average profile
    mean_profile = np.mean(profiles, axis=0)  # average response across all blocks
    if np.max(mean_profile) < 0.01:
        return 0.0  # No ELA signal at all

    # Normalize profiles relative to the mean profile
    deviations = np.std(profiles, axis=0)  # how much blocks vary at each quality
    profile_variance = float(np.mean(deviations))

    # Also check: do some blocks have anomalously high ELA at specific quality levels?
    # This is the "JPEG ghost" effect — if a region was originally saved at Q80,
    # re-compressing at Q80 will show minimal change, while Q70 and Q90 show more.
    block_ranges = np.max(profiles, axis=1) - np.min(profiles, axis=1)
    range_std = float(np.std(block_ranges))

    # Combine signals
    score = 0.0

    # Profile variance: authentic ~0.1–0.5, forged ~1.0–5.0+
    if profile_variance > 3.0:
        score += 0.4
    elif profile_variance > 1.5:
        score += 0.25
    elif profile_variance > 0.5:
        score += 0.1 + (profile_variance - 0.5) * (0.15 / 1.0)

    # Range std: authentic ~0.1–0.3, forged ~0.5–3.0+
    if range_std > 2.0:
        score += 0.3
    elif range_std > 1.0:
        score += 0.15 + (range_std - 1.0) * (0.15 / 1.0)
    elif range_std > 0.3:
        score += (range_std - 0.3) * (0.15 / 0.7)

    # Block-level: percentage of blocks that are strong outliers
    block_means_avg = np.mean(profiles, axis=1)  # average ELA per block
    overall_mean = float(np.mean(block_means_avg))
    if overall_mean > 0.01:
        outlier_threshold = overall_mean * 3.0 + 2.0
        outlier_fraction = float(np.mean(block_means_avg > outlier_threshold))
        if outlier_fraction > 0.1:
            score += 0.3
        elif outlier_fraction > 0.03:
            score += 0.15

    return min(1.0, score)


# ═══════════════════════════════════════════════════════════════
# Signal 2: Noise Inconsistency Analysis
# ═══════════════════════════════════════════════════════════════

def _signal_noise_inconsistency(image):
    """
    Extract high-frequency noise from the image and check if the
    noise level is consistent across all regions.

    Different cameras/sensors produce different noise patterns.
    A spliced region from a different source will have a different
    noise level than the rest of the image.

    Returns a score in [0.0, 1.0] — higher = more suspicious.
    """
    img_arr = np.array(image.convert('L'), dtype=np.float64)

    # Extract noise by subtracting a blurred version (high-pass filter)
    blurred = np.array(
        image.convert('L').filter(ImageFilter.GaussianBlur(radius=2)),
        dtype=np.float64
    )
    noise = img_arr - blurred

    h, w = noise.shape
    block_size = max(32, min(h, w) // 8)

    # Compute local noise standard deviation for each block
    local_noise_levels = []
    for by in range(0, h - block_size + 1, block_size):
        for bx in range(0, w - block_size + 1, block_size):
            block = noise[by:by + block_size, bx:bx + block_size]
            local_noise_levels.append(float(np.std(block)))

    if len(local_noise_levels) < 4:
        return 0.0

    noise_arr = np.array(local_noise_levels)
    noise_mean = float(np.mean(noise_arr))
    noise_std = float(np.std(noise_arr))

    # Coefficient of variation of noise levels across blocks
    # Authentic: noise is very uniform → low CV
    # Forged: some blocks have different noise → high CV
    if noise_mean < 0.1:
        return 0.0  # Synthetic/flat image, can't judge

    cv = noise_std / noise_mean  # coefficient of variation

    # Also check for outlier blocks
    if noise_std > 0.01:
        z_scores = np.abs(noise_arr - noise_mean) / noise_std
        outlier_fraction = float(np.mean(z_scores > 2.5))
    else:
        outlier_fraction = 0.0

    score = 0.0

    # Authentic CV often approaches 1.0+ in real photos with varied textures.
    # Forged CV tends to be much higher (> 1.5) due to harsh splicing.
    if cv > 1.8:
        score += 0.5
    elif cv > 1.4:
        score += 0.25 + (cv - 1.4) * (0.25 / 0.4)
    elif cv > 1.0:
        score += (cv - 1.0) * (0.25 / 0.4)

    # Outlier fraction
    if outlier_fraction > 0.25:
        score += 0.3
    elif outlier_fraction > 0.15:
        score += 0.1 + (outlier_fraction - 0.15) * (0.2 / 0.1)

    # Large absolute difference between min and max noise blocks
    noise_range = float(np.max(noise_arr) - np.min(noise_arr))
    if noise_range > noise_mean * 2.5:
        score += 0.2
    elif noise_range > noise_mean * 1.5:
        score += 0.1

    return min(1.0, score)


# ═══════════════════════════════════════════════════════════════
# Signal 3: JPEG Block Artifact Grid Analysis
# ═══════════════════════════════════════════════════════════════

def _signal_block_artifact(image):
    """
    JPEG compression works on 8×8 pixel blocks. When an image is spliced
    and re-saved, the spliced region's block grid may be offset from the
    host image's grid, creating detectable anomalies at block boundaries.

    We measure the average intensity difference at 8×8 grid boundaries
    vs. non-boundary positions. Manipulated images often show weaker or
    inconsistent block artifacts in spliced regions.

    Returns a score in [0.0, 1.0] — higher = more suspicious.
    """
    img_arr = np.array(image.convert('L'), dtype=np.float64)
    h, w = img_arr.shape

    if h < 32 or w < 32:
        return 0.0

    # Measure horizontal block boundary strength across the image
    block_size = 8
    n_regions_y = h // (block_size * 4)
    n_regions_x = w // (block_size * 4)

    if n_regions_y < 2 or n_regions_x < 2:
        return 0.0

    # Compute block boundary strength for each region
    region_strengths = []
    region_h = (h // n_regions_y)
    region_w = (w // n_regions_x)

    for ry in range(n_regions_y):
        for rx in range(n_regions_x):
            y_start = ry * region_h
            y_end = min(y_start + region_h, h - 1)
            x_start = rx * region_w
            x_end = min(x_start + region_w, w - 1)

            region = img_arr[y_start:y_end, x_start:x_end]
            rh, rw = region.shape

            # Measure horizontal boundary strength
            boundary_diffs = []
            non_boundary_diffs = []

            for y in range(rh - 1):
                for x in range(rw - 1):
                    diff = abs(float(region[y, x]) - float(region[y, x + 1]))
                    if (x_start + x + 1) % block_size == 0:
                        boundary_diffs.append(diff)
                    else:
                        non_boundary_diffs.append(diff)

            if boundary_diffs and non_boundary_diffs:
                strength = np.mean(boundary_diffs) - np.mean(non_boundary_diffs)
                region_strengths.append(float(strength))

    if len(region_strengths) < 4:
        return 0.0

    strengths = np.array(region_strengths)
    strength_std = float(np.std(strengths))
    strength_mean = float(np.mean(strengths))

    score = 0.0

    # High variance in block boundary strength across regions = suspicious
    # (some regions have stronger artifacts than others → different compression history)
    if strength_mean != 0:
        strength_cv = strength_std / (abs(strength_mean) + 0.01)
    else:
        strength_cv = 0.0

    if strength_cv > 2.0:
        score += 0.5
    elif strength_cv > 1.0:
        score += 0.25 + (strength_cv - 1.0) * (0.25 / 1.0)
    elif strength_cv > 0.5:
        score += (strength_cv - 0.5) * (0.25 / 0.5)

    # Check for regions with negative strength (weaker boundaries than average)
    # which may indicate they were compressed at a different quality
    negative_fraction = float(np.mean(strengths < -0.5))
    if negative_fraction > 0.2:
        score += 0.3
    elif negative_fraction > 0.05:
        score += 0.1

    return min(1.0, score)


# ═══════════════════════════════════════════════════════════════
# Signal 4: Color Channel Correlation Consistency
# ═══════════════════════════════════════════════════════════════

def _signal_color_consistency(image):
    """
    Natural photographs have consistent correlations between RGB channels
    due to the physics of light and the camera sensor. When regions are
    spliced from different images, these correlations change.

    We measure the correlation between color channels in local blocks
    and check if they're consistent across the image.

    Returns a score in [0.0, 1.0] — higher = more suspicious.
    """
    img_arr = np.array(image.convert('RGB'), dtype=np.float64)
    h, w, _ = img_arr.shape

    block_size = max(32, min(h, w) // 8)
    correlations = []

    for by in range(0, h - block_size + 1, block_size):
        for bx in range(0, w - block_size + 1, block_size):
            block = img_arr[by:by + block_size, bx:bx + block_size]
            r = block[:, :, 0].flatten()
            g = block[:, :, 1].flatten()
            b = block[:, :, 2].flatten()

            # Skip very flat blocks (solid color regions)
            if np.std(r) < 2 or np.std(g) < 2 or np.std(b) < 2:
                continue

            # Compute inter-channel correlations
            try:
                rg_corr = float(np.corrcoef(r, g)[0, 1])
                rb_corr = float(np.corrcoef(r, b)[0, 1])
                gb_corr = float(np.corrcoef(g, b)[0, 1])

                if not (np.isnan(rg_corr) or np.isnan(rb_corr) or np.isnan(gb_corr)):
                    correlations.append((rg_corr, rb_corr, gb_corr))
            except Exception:
                continue

    if len(correlations) < 4:
        return 0.0

    corr_arr = np.array(correlations)  # shape: (n_blocks, 3)

    # Compute consistency: std of each correlation type across blocks
    rg_std = float(np.std(corr_arr[:, 0]))
    rb_std = float(np.std(corr_arr[:, 1]))
    gb_std = float(np.std(corr_arr[:, 2]))

    avg_corr_std = (rg_std + rb_std + gb_std) / 3.0

    score = 0.0

    # Authentic: avg_corr_std ~0.1–0.30 (can be higher for colorful images)
    # Forged:   avg_corr_std ~0.4–0.6+ (inconsistent due to different sources)
    if avg_corr_std > 0.5:
        score += 0.6
    elif avg_corr_std > 0.35:
        score += 0.3 + (avg_corr_std - 0.35) * (0.3 / 0.15)
    elif avg_corr_std > 0.25:
        score += (avg_corr_std - 0.25) * (0.3 / 0.10)

    # Check for outlier blocks (blocks with very different correlations)
    mean_corr = np.mean(corr_arr, axis=0)
    dists = np.sqrt(np.sum((corr_arr - mean_corr) ** 2, axis=1))
    outlier_fraction = float(np.mean(dists > 0.8))

    if outlier_fraction > 0.2:
        score += 0.3
    elif outlier_fraction > 0.1:
        score += 0.1 + (outlier_fraction - 0.1) * (0.2 / 0.1)

    return min(1.0, score)


# ═══════════════════════════════════════════════════════════════
# Signal 5: Metadata Forensics
# ═══════════════════════════════════════════════════════════════

def extract_metadata(image_path):
    """
    Extracts EXIF metadata from the image.
    Returns an empty dict on failure instead of crashing.
    """
    try:
        with open(image_path, 'rb') as f:
            tags = exifread.process_file(f, details=False)

        metadata = {}
        for tag in tags.keys():
            if tag not in ('JPEGThumbnail', 'TIFFThumbnail', 'Filename', 'EXIF MakerNote'):
                metadata[tag] = str(tags[tag])

        return metadata
    except Exception as e:
        print(f"Metadata extraction error: {e}")
        return {}


def _signal_metadata(metadata):
    """
    Score suspicion based on EXIF metadata anomalies.
    Returns a score in [0.0, 1.0].
    """
    score = 0.0
    software_tag = str(metadata.get('Image Software', '')).lower()

    # Known photo editing software
    suspicious_software = ['photoshop', 'gimp', 'lightroom', 'canva',
                           'illustrator', 'paint', 'snapseed', 'pixlr']
    if any(sw in software_tag for sw in suspicious_software):
        score += 0.4

    # Timestamp inconsistencies
    date_original = metadata.get('EXIF DateTimeOriginal')
    date_digitized = metadata.get('EXIF DateTimeDigitized')
    if date_original and date_digitized and date_original != date_digitized:
        score += 0.3

    # Missing all camera info suggests heavy processing
    has_camera = any(key in metadata for key in ['Image Make', 'Image Model'])
    has_exif = any(key.startswith('EXIF') for key in metadata)
    if has_exif and not has_camera:
        score += 0.2

    # No metadata at all is mildly suspicious (could be screenshot or heavily processed)
    if len(metadata) == 0:
        score += 0.1

    return min(1.0, score)


# ═══════════════════════════════════════════════════════════════
# Ensemble: Combine All Signals
# ═══════════════════════════════════════════════════════════════

def _compute_ensemble_score(image, metadata):
    """
    Run all forensic signals and combine them with learned weights.
    Returns (fake_score, signal_details).
    """
    # Run all signals
    s_ela = _signal_multi_ela(image)
    s_noise = _signal_noise_inconsistency(image)
    s_block = _signal_block_artifact(image)
    s_color = _signal_color_consistency(image)
    s_meta = _signal_metadata(metadata)

    # Weighted combination
    # Weights reflect empirical reliability of each signal
    weights = {
        'multi_ela': 0.30,       # Strong for compression-based forgeries
        'noise': 0.25,           # Strong for cross-source splicing
        'block_artifact': 0.15,  # Moderate — depends on JPEG quality
        'color_consistency': 0.20,  # Strong for cross-image splicing
        'metadata': 0.10,       # Supplementary evidence only
    }

    weighted_score = (
        s_ela * weights['multi_ela'] +
        s_noise * weights['noise'] +
        s_block * weights['block_artifact'] +
        s_color * weights['color_consistency'] +
        s_meta * weights['metadata']
    )

    # Anomaly Boost: Prevent severe manipulations detected by one signal from
    # being diluted by dead signals (e.g., ELA being 0 due to WhatsApp compression)
    max_signal = max(s_ela, s_noise, s_block, s_color)
    if max_signal > 0.5:
        # If any signal is very strong, ensure the baseline score is at least 
        # a high percentage of that signal, avoiding dilution
        weighted_score = max(weighted_score, max_signal * 0.6)

    # Convert to percentage [0, 100]
    fake_score = weighted_score * 100.0

    # Apply a slight sigmoid to push ambiguous scores away from the middle
    # Center shifted to 22 and steepness increased to handle hard forgeries
    # where compression artifacts are destroyed (e.g., WhatsApp).
    center = 22.0
    steepness = 0.15
    fake_score = 100.0 / (1.0 + np.exp(-steepness * (fake_score - center)))

    signal_details = {
        'multi_ela': float(round(s_ela * 100, 1)),
        'noise_inconsistency': float(round(s_noise * 100, 1)),
        'block_artifact': float(round(s_block * 100, 1)),
        'color_consistency': float(round(s_color * 100, 1)),
        'metadata': float(round(s_meta * 100, 1)),
    }

    return float(round(fake_score, 2)), signal_details


# ═══════════════════════════════════════════════════════════════
# ML Prediction (if model available)
# ═══════════════════════════════════════════════════════════════

def predict_tampering(ela_image, image, metadata):
    """
    Predicts if the image is tampered.
    Uses CNN model if available, otherwise uses multi-signal forensic ensemble.
    """
    model = get_model()
    if model is None:
        fake_score, details = _compute_ensemble_score(image, metadata)
        return fake_score, details

    try:
        ela_resized = ela_image.resize((128, 128))
        ela_array = np.array(ela_resized).astype(np.float32) / 255.0
        ela_input = np.expand_dims(ela_array, axis=0)

        prediction = model.predict(ela_input, verbose=0)
        score = float(prediction[0][0])
        fake_probability = (1.0 - score) * 100.0

        return float(fake_probability), None
    except Exception as e:
        print(f"Prediction Error: {e}. Falling back to ensemble.")
        fake_score, details = _compute_ensemble_score(image, metadata)
        return fake_score, details


# ═══════════════════════════════════════════════════════════════
# Main Analysis Orchestrator
# ═══════════════════════════════════════════════════════════════

def analyze_image(image_path):
    """
    Orchestrates the full analysis pipeline:
      1. ELA visualization (for UI)
      2. EXIF metadata extraction
      3. Multi-signal forensic analysis
    """
    # Generate ELA image for visualization
    ela_filename, ela_pil = perform_ela(image_path)

    # Load the actual image for forensic analysis
    image = _ensure_jpeg(image_path)

    # Extract metadata
    metadata = extract_metadata(image_path)

    # Run prediction (multi-signal ensemble or CNN)
    fake_score, signal_details = predict_tampering(ela_pil, image, metadata)

    # Threshold
    is_suspicious = bool(fake_score > 50.0)

    result = {
        'ela_image': ela_filename,
        'metadata': metadata,
        'is_suspicious': is_suspicious,
        'fake_score': float(round(fake_score, 2)),
    }

    # Include signal breakdown if available (ensemble mode)
    if isinstance(signal_details, dict):
        result['signal_details'] = signal_details

    return result
