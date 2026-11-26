import os
import numpy as np

# Suppress TF logs
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3' 

try:
    import tensorflow as tf
    from tensorflow.keras.models import load_model
    print("TensorFlow imported successfully.")
except ImportError:
    print("TensorFlow not installed.")
    exit(1)

MODEL_PATH = os.path.join(os.path.dirname(__file__), 'trained_model.h5')

if not os.path.exists(MODEL_PATH):
    print(f"Model file not found at {MODEL_PATH}")
    exit(1)

try:
    print("Loading model...")
    model = load_model(MODEL_PATH)
    print("Model loaded successfully.")
    
    # Create dummy input: 1 image, 128x128, 3 channels
    dummy_input = np.random.rand(1, 128, 128, 3).astype(np.float32)
    
    print("Running prediction on dummy input...")
    output = model.predict(dummy_input, verbose=0)
    print(f"Prediction Output: {output}")
    print("ML Subsystem Verification: PASSED")

except Exception as e:
    print(f"Verification FAILED: {e}")
