"""
Creates a valid emotion_model.hdf5 using the same architecture
expected by detection.py and detection_advanced.py.

Run this if:
  - emotion_model.hdf5 is missing or corrupted
  - download_model.py fails to get a working file

The resulting model is UNTRAINED (random weights) but produces valid
output shapes. Replace with a properly-trained model for real accuracy.
"""

import os
import numpy as np

print("="*60)
print("  Emotion Model Creator")
print("="*60)

# ── 1. Try downloading a known-good pre-trained model first ──────────
import urllib.request

URLS = [
    # FER+ model from Omar Seddati (widely verified, ~80 MB)
    (
        "https://github.com/omar-florentino/facial-emotion-recognition/raw/main/emotion_model.hdf5",
        "emotion_model.hdf5"
    ),
]

def try_download(url, dest):
    try:
        print(f"\n⬇  Trying: {url}")
        urllib.request.urlretrieve(url, dest)
        size = os.path.getsize(dest)
        print(f"   Downloaded {size:,} bytes")
        if size > 5_000_000:          # must be > 5 MB to be a real model
            print("✅ Download looks valid!")
            return True
        os.remove(dest)
        print("❌ File too small – skipping")
    except Exception as e:
        print(f"❌ Failed: {e}")
    return False

downloaded = False
for url, dest in URLS:
    if try_download(url, dest):
        downloaded = True
        break

# ── 2. If download failed, build a structurally-valid model ──────────
if not downloaded:
    print("\n⚠  Could not download a pre-trained model.")
    print("   Building a valid model architecture with random weights …")
    print("   (Accuracy will be poor until you train with real data.)\n")

    import tensorflow as tf
    import keras
    from keras import layers, models

    print(f"TensorFlow : {tf.__version__}")
    print(f"Keras      : {keras.__version__}")

    # Same architecture the detection scripts expect:
    # Input  (1, 48, 48, 1)  →  Output  (1, 7)
    model = models.Sequential([
        layers.Input(shape=(48, 48, 1)),

        layers.Conv2D(32, (3,3), padding='same', activation='relu'),
        layers.Conv2D(64, (3,3), padding='same', activation='relu'),
        layers.MaxPooling2D(2, 2),
        layers.Dropout(0.25),

        layers.Conv2D(128, (3,3), padding='same', activation='relu'),
        layers.MaxPooling2D(2, 2),
        layers.Conv2D(128, (3,3), padding='same', activation='relu'),
        layers.MaxPooling2D(2, 2),
        layers.Dropout(0.25),

        layers.Flatten(),
        layers.Dense(1024, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(7, activation='softmax'),
    ], name="emotion_detector")

    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    model.summary()

    # Save in legacy HDF5 format (compatible with tf-keras loader)
    model.save("emotion_model.hdf5")
    size = os.path.getsize("emotion_model.hdf5")
    print(f"\n✅ Saved emotion_model.hdf5 ({size:,} bytes)")
    print("   NOTE: This model has RANDOM WEIGHTS.")
    print("   Train with FER2013 data for real detection accuracy.")

# ── 3. Verify the saved file loads correctly ─────────────────────────
print("\n🔍 Verifying model can be loaded …")
try:
    import tf_keras
    m = tf_keras.models.load_model("emotion_model.hdf5")
    print(f"✅ Model verified!  input={m.input_shape}  output={m.output_shape}")
    # Quick smoke test
    dummy = np.zeros((1, 48, 48, 1), dtype=np.float32)
    pred  = m.predict(dummy, verbose=0)
    print(f"✅ Prediction test passed: {pred.shape}  sum={pred.sum():.4f}")
except Exception as e:
    print(f"❌ Verification failed: {e}")

print("\n" + "="*60)
print("  Done. You can now run detection.py or detection_advanced.py")
print("="*60)
