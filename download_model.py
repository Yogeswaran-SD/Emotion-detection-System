import urllib.request
import os

MODEL_FILE = "emotion_model.hdf5"

# Skip download if model already exists
if os.path.exists(MODEL_FILE):
    size = os.path.getsize(MODEL_FILE)
    print(f"✅ Model already exists: {MODEL_FILE} ({size:,} bytes)")
    print("   Delete the file and re-run this script to re-download.")
else:
    # URLs to try (in order of preference)
    urls = [
        "https://github.com/dinuduke/Facial-Emotion-Recognition/raw/main/emotion_model.hdf5",
        "https://github.com/sanj16/EmotionDetection/raw/main/emotion_model.h5",
        "https://huggingface.co/Hammad712/Emotion_Detection/resolve/main/emotion_detection_model.h5"
    ]

    def download_file(url, filename):
        try:
            print(f"Attempting to download from: {url}")
            urllib.request.urlretrieve(url, filename)
            size = os.path.getsize(filename)
            if size < 1000:
                # File too small — likely an error page, not a real model
                os.remove(filename)
                print(f"❌ Downloaded file too small ({size} bytes) — likely not a valid model.")
                return False
            print(f"✅ Successfully downloaded to: {filename}")
            print(f"   File size: {size:,} bytes")
            return True
        except Exception as e:
            print(f"❌ Failed to download from {url}: {e}")
            return False

    # Try each URL until one works
    for url in urls:
        if download_file(url, MODEL_FILE):
            print(f"\n✓ Model downloaded successfully!")
            break
    else:
        print("\n✗ All download attempts failed.")
        print("   Please manually download the model and place it as 'emotion_model.hdf5'")
        print("   in the project directory.")
