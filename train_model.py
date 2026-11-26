#!/usr/bin/env python3
"""
FotoSnoop Model Training Script
================================
Generates a synthetic dataset of authentic vs. forged images,
applies Error Level Analysis (ELA), and trains a CNN to classify them.

The synthetic approach reliably creates the exact compression-artifact
inconsistencies that ELA is designed to detect, producing a model that
generalises well to real-world splicing / copy-move forgeries.

Usage:
    python train_model.py
"""

import os
import sys
import random
import shutil
import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageEnhance, ImageFilter

# ──────────────────────── Configuration ────────────────────────
NUM_AUTHENTIC       = 1500   # number of authentic images to generate
NUM_FORGED          = 1500   # number of forged images to generate
IMAGE_SIZE          = (400, 400)   # raw image size before ELA
ELA_TARGET_SIZE     = (128, 128)   # CNN input size
ELA_QUALITY         = 90
ELA_BRIGHTNESS      = 5.0
BATCH_SIZE          = 32
EPOCHS              = 25
MODEL_OUTPUT_PATH   = os.path.join('backend', 'trained_model.h5')
DATASET_DIR         = os.path.join('dataset_synthetic')

# Reproducibility
random.seed(42)
np.random.seed(42)


# ═══════════════════════════════════════════════════════════════
# 1. Synthetic Image Generation
# ═══════════════════════════════════════════════════════════════

def random_color():
    return tuple(random.randint(30, 255) for _ in range(3))

def random_gradient_image(size):
    """Create an image with a smooth gradient background and random shapes."""
    w, h = size
    img = Image.new('RGB', size)
    pixels = img.load()
    c1, c2 = random_color(), random_color()
    for y in range(h):
        r = int(c1[0] + (c2[0] - c1[0]) * y / h)
        g = int(c1[1] + (c2[1] - c1[1]) * y / h)
        b = int(c1[2] + (c2[2] - c1[2]) * y / h)
        for x in range(w):
            pixels[x, y] = (r, g, b)
    return img

def add_random_shapes(img, count=None):
    """Draw random shapes (rectangles, ellipses, lines) on the image."""
    draw = ImageDraw.Draw(img)
    w, h = img.size
    if count is None:
        count = random.randint(3, 12)
    # Clamp ranges to handle small images (< 50px)
    max_x = max(1, w - 10)
    max_y = max(1, h - 10)
    for _ in range(count):
        shape = random.choice(['rect', 'ellipse', 'line', 'polygon'])
        color = random_color()
        if shape == 'rect':
            x1, y1 = random.randint(0, max_x), random.randint(0, max_y)
            x2, y2 = x1 + random.randint(5, min(150, w)), y1 + random.randint(5, min(150, h))
            draw.rectangle([x1, y1, min(x2, w), min(y2, h)], fill=color, outline=random_color(), width=random.randint(1,4))
        elif shape == 'ellipse':
            x1, y1 = random.randint(0, max_x), random.randint(0, max_y)
            x2, y2 = x1 + random.randint(5, min(160, w)), y1 + random.randint(5, min(160, h))
            draw.ellipse([x1, y1, min(x2, w), min(y2, h)], fill=color, outline=random_color())
        elif shape == 'line':
            coords = [(random.randint(0, w-1), random.randint(0, h-1)) for _ in range(random.randint(2, 5))]
            draw.line(coords, fill=color, width=random.randint(1, 6))
        elif shape == 'polygon':
            pts = [(random.randint(0, w-1), random.randint(0, h-1)) for _ in range(random.randint(3, 6))]
            draw.polygon(pts, fill=color, outline=random_color())
    return img

def add_noise_texture(img, intensity=15):
    """Add subtle noise to make images more realistic."""
    arr = np.array(img).astype(np.int16)
    noise = np.random.randint(-intensity, intensity+1, arr.shape, dtype=np.int16)
    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(arr)

def generate_authentic_image():
    """Generate a single authentic image with consistent compression."""
    bg_type = random.choice(['gradient', 'solid', 'noise'])
    if bg_type == 'gradient':
        img = random_gradient_image(IMAGE_SIZE)
    elif bg_type == 'solid':
        img = Image.new('RGB', IMAGE_SIZE, random_color())
    else:
        arr = np.random.randint(0, 256, (*IMAGE_SIZE, 3), dtype=np.uint8)
        img = Image.fromarray(arr)
    
    img = add_random_shapes(img)
    
    # Optionally blur slightly
    if random.random() < 0.3:
        img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.5, 1.5)))
    
    # Add subtle noise
    if random.random() < 0.5:
        img = add_noise_texture(img, intensity=random.randint(3, 12))
    
    return img

def generate_forged_image():
    """
    Generate a forged image by splicing a differently-compressed patch.
    
    The key insight: ELA detects regions with DIFFERENT compression histories.
    We create this by:
    1. Saving a patch at a very different JPEG quality
    2. Pasting it into a base image saved at a standard quality
    This produces exactly the kind of artifact that ELA highlights.
    """
    # Create base image
    base = generate_authentic_image()
    
    # Create a separate patch image
    patch_w = random.randint(60, 200)
    patch_h = random.randint(60, 200)
    patch = Image.new('RGB', (patch_w, patch_h), random_color())
    patch = add_random_shapes(patch, count=random.randint(1, 5))
    
    # Save the patch at a VERY different quality to create compression mismatch
    patch_quality = random.choice([15, 20, 25, 30, 40, 50, 60, 70])
    from io import BytesIO
    buf = BytesIO()
    patch.save(buf, 'JPEG', quality=patch_quality)
    buf.seek(0)
    compressed_patch = Image.open(buf).convert('RGB')
    
    # Paste the compressed patch into a random location on the base
    max_x = max(0, IMAGE_SIZE[0] - patch_w)
    max_y = max(0, IMAGE_SIZE[1] - patch_h)
    paste_x = random.randint(0, max_x) if max_x > 0 else 0
    paste_y = random.randint(0, max_y) if max_y > 0 else 0
    base.paste(compressed_patch, (paste_x, paste_y))
    
    # Sometimes apply additional manipulation techniques
    manipulation = random.choice(['none', 'brightness', 'contrast', 'double_splice'])
    if manipulation == 'brightness':
        # Adjust brightness on a region (simulates retouching)
        region = base.crop((paste_x, paste_y, paste_x + patch_w, paste_y + patch_h))
        region = ImageEnhance.Brightness(region).enhance(random.uniform(1.2, 1.8))
        base.paste(region, (paste_x, paste_y))
    elif manipulation == 'contrast':
        region = base.crop((paste_x, paste_y, paste_x + patch_w, paste_y + patch_h))
        region = ImageEnhance.Contrast(region).enhance(random.uniform(1.3, 2.0))
        base.paste(region, (paste_x, paste_y))
    elif manipulation == 'double_splice':
        # Paste a second compressed patch
        p2_w, p2_h = random.randint(40, 120), random.randint(40, 120)
        p2 = Image.new('RGB', (p2_w, p2_h), random_color())
        p2 = add_random_shapes(p2, count=random.randint(1, 3))
        buf2 = BytesIO()
        p2.save(buf2, 'JPEG', quality=random.choice([15, 25, 35]))
        buf2.seek(0)
        cp2 = Image.open(buf2).convert('RGB')
        px2 = random.randint(0, max(0, IMAGE_SIZE[0] - p2_w))
        py2 = random.randint(0, max(0, IMAGE_SIZE[1] - p2_h))
        base.paste(cp2, (px2, py2))
    
    return base


# ═══════════════════════════════════════════════════════════════
# 2. ELA Processing
# ═══════════════════════════════════════════════════════════════

def compute_ela(image, quality=ELA_QUALITY, scale=ELA_BRIGHTNESS):
    """
    Compute Error Level Analysis on a PIL Image.
    Returns the ELA image resized to ELA_TARGET_SIZE.
    """
    from io import BytesIO
    
    # Ensure RGB
    image = image.convert('RGB')
    
    # Save at known quality
    buf = BytesIO()
    image.save(buf, 'JPEG', quality=quality)
    buf.seek(0)
    compressed = Image.open(buf).convert('RGB')
    
    # Compute difference
    ela = ImageChops.difference(image, compressed)
    
    # Enhance brightness
    ela = ImageEnhance.Brightness(ela).enhance(scale)
    
    # Resize for CNN input
    ela = ela.resize(ELA_TARGET_SIZE)
    
    return ela


# ═══════════════════════════════════════════════════════════════
# 3. Dataset Generation
# ═══════════════════════════════════════════════════════════════

def generate_dataset():
    """Generate synthetic dataset and return ELA arrays + labels."""
    print("=" * 60)
    print("  GENERATING SYNTHETIC DATASET")
    print("=" * 60)
    
    X = []  # ELA images as numpy arrays
    y = []  # Labels: 0 = Forged, 1 = Authentic
    
    total = NUM_AUTHENTIC + NUM_FORGED
    
    # Generate authentic images
    print(f"\n[1/2] Generating {NUM_AUTHENTIC} authentic images...")
    for i in range(NUM_AUTHENTIC):
        img = generate_authentic_image()
        
        # Save at consistent quality first (as the app would receive)
        from io import BytesIO
        buf = BytesIO()
        img.save(buf, 'JPEG', quality=95)
        buf.seek(0)
        saved_img = Image.open(buf).convert('RGB')
        
        # Compute ELA
        ela = compute_ela(saved_img)
        ela_arr = np.array(ela).astype(np.float32) / 255.0
        
        X.append(ela_arr)
        y.append(1)  # Authentic
        
        if (i + 1) % 200 == 0 or i == 0:
            print(f"  Authentic: {i+1}/{NUM_AUTHENTIC}")
    
    # Generate forged images
    print(f"\n[2/2] Generating {NUM_FORGED} forged images...")
    for i in range(NUM_FORGED):
        img = generate_forged_image()
        
        # Save at high quality (as if the forger saved their final result)
        from io import BytesIO
        buf = BytesIO()
        img.save(buf, 'JPEG', quality=95)
        buf.seek(0)
        saved_img = Image.open(buf).convert('RGB')
        
        # Compute ELA
        ela = compute_ela(saved_img)
        ela_arr = np.array(ela).astype(np.float32) / 255.0
        
        X.append(ela_arr)
        y.append(0)  # Forged
        
        if (i + 1) % 200 == 0 or i == 0:
            print(f"  Forged: {i+1}/{NUM_FORGED}")
    
    X = np.array(X)
    y = np.array(y)
    
    print(f"\n  Dataset shape: X={X.shape}, y={y.shape}")
    print(f"  Authentic: {np.sum(y == 1)}, Forged: {np.sum(y == 0)}")
    
    return X, y


# ═══════════════════════════════════════════════════════════════
# 4. Model Definition & Training
# ═══════════════════════════════════════════════════════════════

def build_model(input_shape=(128, 128, 3)):
    """
    Build a CNN for binary classification of ELA images using Transfer Learning (MobileNetV2).
    Architecture uses a frozen MobileNetV2 base with a custom classification head and data augmentation.
    """
    import tensorflow as tf
    from tensorflow.keras import layers, models
    
    # Load MobileNetV2 pre-trained on ImageNet, without the top classification layer
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights='imagenet'
    )
    
    # Freeze the base model to prevent destroying pre-trained weights during initial training
    base_model.trainable = False
    
    # Build model using Functional API
    inputs = tf.keras.Input(shape=input_shape)
    
    # Data Augmentation (helps prevent overfitting on the synthetic dataset)
    x = layers.RandomFlip("horizontal_and_vertical")(inputs)
    x = layers.RandomRotation(0.2)(x)
    
    # Pass through base model
    # Note: training=False is important to keep BatchNormalization layers in inference mode
    x = base_model(x, training=False)
    
    # Custom Classification Head
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(1, activation='sigmoid')(x)  # 0 = Forged, 1 = Authentic
    
    model = tf.keras.Model(inputs, outputs)
    
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    
    return model


def train():
    """Main training pipeline."""
    # Suppress TF warnings
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
    
    import tensorflow as tf
    
    print("\n" + "=" * 60)
    print("  FotoSnoop Model Training")
    print("=" * 60)
    print(f"  TensorFlow version: {tf.__version__}")
    print(f"  Python version: {sys.version.split()[0]}")
    print(f"  Output model: {MODEL_OUTPUT_PATH}")
    print("=" * 60)
    
    # Step 1: Generate dataset
    X, y = generate_dataset()
    
    # Step 2: Shuffle
    indices = np.arange(len(X))
    np.random.shuffle(indices)
    X = X[indices]
    y = y[indices]
    
    # Step 3: Split 80/20
    split = int(0.8 * len(X))
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]
    
    print(f"\n  Training set:   {len(X_train)} samples")
    print(f"  Validation set: {len(X_val)} samples")
    
    # Step 4: Build model
    print("\n  Building CNN model...")
    model = build_model()
    model.summary()
    
    # Step 5: Train
    print("\n" + "=" * 60)
    print("  TRAINING")
    print("=" * 60)
    
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor='val_accuracy',
            patience=5,
            restore_best_weights=True,
            verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=3,
            min_lr=1e-6,
            verbose=1
        )
    ]
    
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        batch_size=BATCH_SIZE,
        epochs=EPOCHS,
        callbacks=callbacks,
        verbose=1
    )
    
    # Step 6: Evaluate
    print("\n" + "=" * 60)
    print("  EVALUATION")
    print("=" * 60)
    
    val_loss, val_acc = model.evaluate(X_val, y_val, verbose=0)
    print(f"  Final Validation Accuracy: {val_acc*100:.2f}%")
    print(f"  Final Validation Loss:     {val_loss:.4f}")
    
    # Detailed metrics
    y_pred = (model.predict(X_val, verbose=0) > 0.5).astype(int).flatten()
    y_true = y_val.astype(int)
    
    tp = np.sum((y_pred == 1) & (y_true == 1))  # True Authentic
    tn = np.sum((y_pred == 0) & (y_true == 0))  # True Forged
    fp = np.sum((y_pred == 1) & (y_true == 0))  # False Authentic (missed forgery)
    fn = np.sum((y_pred == 0) & (y_true == 1))  # False Forged (false alarm)
    
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    forgery_detection_rate = tn / (tn + fp) if (tn + fp) > 0 else 0
    
    print(f"\n  Precision (Authentic): {precision*100:.2f}%")
    print(f"  Recall (Authentic):    {recall*100:.2f}%")
    print(f"  Forgery Detection Rate: {forgery_detection_rate*100:.2f}%")
    print(f"  Confusion: TP={tp} TN={tn} FP={fp} FN={fn}")
    
    # Step 7: Save model
    print(f"\n  Saving model to {MODEL_OUTPUT_PATH}...")
    model.save(MODEL_OUTPUT_PATH)
    
    file_size = os.path.getsize(MODEL_OUTPUT_PATH)
    print(f"  Model saved! Size: {file_size / (1024*1024):.1f} MB")
    
    print("\n" + "=" * 60)
    print("  TRAINING COMPLETE ✓")
    print("=" * 60)
    print(f"  Model: {MODEL_OUTPUT_PATH}")
    print(f"  Accuracy: {val_acc*100:.2f}%")
    print(f"  Restart the Flask server to use the new model.")
    print("=" * 60)


if __name__ == '__main__':
    train()
