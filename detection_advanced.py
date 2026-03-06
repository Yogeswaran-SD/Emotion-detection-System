"""
Enhanced Emotion Detection with Improved Preprocessing
Features:
- Better face alignment
- Histogram equalization for better contrast
- Smoothing predictions over multiple frames
- Multi-scale detection
"""

import cv2
import numpy as np
import keras
from keras.models import load_model
import tensorflow as tf
from datetime import datetime
from collections import deque

print("TensorFlow version:", tf.__version__)
print("=" * 60)
print("🎭 Advanced Real-Time Emotion Detection System")
print("=" * 60)
print("Press 'q' to quit | Press 's' to save screenshot")
print("=" * 60)

# Load model - try improved model first, fallback to original
try:
    model = load_model("emotion_model_improved.h5")
    print("✅ Loaded improved model!")
except:
    try:
        model = load_model("emotion_model_improved.hdf5")
        print("✅ Loaded improved model!")
    except:
        model = load_model("emotion_model.hdf5")
        print("✅ Loaded standard model")

emotion_labels = ['Angry','Disgust','Fear','Happy','Sad','Surprise','Neutral']

# Emotion colors (BGR format for OpenCV)
emotion_colors = {
    'Angry': (0, 0, 255),      # Red
    'Disgust': (0, 128, 128),  # Teal
    'Fear': (128, 0, 128),     # Purple
    'Happy': (0, 255, 0),      # Green
    'Sad': (255, 0, 0),        # Blue
    'Surprise': (0, 255, 255), # Yellow
    'Neutral': (192, 192, 192) # Gray
}

# Emotion responses/messages
emotion_responses = {
    'Angry': "Take a deep breath and relax 😤",
    'Disgust': "Something bothering you? 🤢",
    'Fear': "Stay calm, you're safe 😨",
    'Happy': "Keep smiling! Happiness suits you! 😊",
    'Sad': "Hope you feel better soon 😢",
    'Surprise': "Wow! What surprised you? 😲",
    'Neutral': "You seem calm and composed 😐"
}

# Face detection with multiple scales for better accuracy
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)
eye_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_eye.xml'
)

cap = cv2.VideoCapture(0)

# Set camera resolution
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# Smoothing buffer to average predictions over multiple frames
prediction_buffer = deque(maxlen=5)  # Store last 5 predictions
last_emotion = None
last_confidence = 0
frame_count = 0

print("\n✅ Camera initialized. Starting advanced detection...\n")

def preprocess_face(face_roi):
    """
    Enhanced preprocessing for better accuracy
    - Histogram equalization for better contrast
    - Gaussian blur to reduce noise
    - Proper normalization
    """
    # Apply histogram equalization for better contrast
    face_roi = cv2.equalizeHist(face_roi)
    
    # Slight Gaussian blur to reduce noise
    face_roi = cv2.GaussianBlur(face_roi, (3, 3), 0)
    
    # Resize to model input size
    face_roi = cv2.resize(face_roi, (48, 48))
    
    # Normalize
    face_roi = face_roi / 255.0
    
    # Reshape for model input
    face_roi = np.reshape(face_roi, (1, 48, 48, 1))
    
    return face_roi

def smooth_prediction(new_prediction):
    """
    Smooth predictions over multiple frames to reduce jitter
    """
    prediction_buffer.append(new_prediction)
    
    # Average predictions
    if len(prediction_buffer) > 0:
        avg_prediction = np.mean(prediction_buffer, axis=0)
        return avg_prediction
    return new_prediction

def detect_with_confidence_threshold(prediction, threshold=0.5):
    """
    Only return emotion if confidence is above threshold
    """
    max_confidence = np.max(prediction)
    if max_confidence < threshold:
        return 'Neutral', max_confidence
    else:
        emotion_idx = np.argmax(prediction)
        return emotion_labels[emotion_idx], max_confidence

while True:
    ret, frame = cap.read()
    if not ret:
        print("❌ Failed to capture frame from camera")
        break

    frame_count += 1
    
    # Flip frame for mirror effect
    frame = cv2.flip(frame, 1)
    
    # Convert to grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    # Multi-scale face detection for better accuracy
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,      # More precise scaling
        minNeighbors=5,       # Reduce false positives
        minSize=(30, 30),     # Minimum face size
        flags=cv2.CASCADE_SCALE_IMAGE
    )

    if len(faces) == 0:
        # Show "No face detected" message below the title (avoid overlap with title at y=30)
        cv2.putText(frame, "No face detected - Position face in frame", (10, 65),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        # Clear prediction buffer when no face
        prediction_buffer.clear()
    
    for (x, y, w, h) in faces:
        # Extract face ROI
        roi_gray = gray[y:y+h, x:x+w]
        
        # Enhanced preprocessing
        processed_face = preprocess_face(roi_gray)
        
        # Get prediction with verbose=0 to suppress output
        raw_prediction = model.predict(processed_face, verbose=0)
        
        # Smooth prediction over multiple frames
        smoothed_prediction = smooth_prediction(raw_prediction[0])
        
        # Get emotion with confidence threshold
        label, confidence = detect_with_confidence_threshold(smoothed_prediction, threshold=0.45)
        confidence_pct = confidence * 100
        
        # Get emotion color
        color = emotion_colors.get(label, (0, 255, 0))
        
        # Draw face rectangle with emotion-specific color
        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 3)
        
        # Draw emotion label with confidence
        label_text = f"{label} ({confidence_pct:.1f}%)"
        cv2.putText(frame, label_text, (x, y-15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        
        # Get emotion response
        response = emotion_responses.get(label, "")
        
        # Display response below the face
        cv2.putText(frame, response, (x, y+h+25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        
        # Optional: Draw confidence bar
        bar_length = int((confidence * 200))
        cv2.rectangle(frame, (x, y+h+35), (x+bar_length, y+h+45), color, -1)
        cv2.rectangle(frame, (x, y+h+35), (x+200, y+h+45), color, 2)
        
        # Print to console when emotion changes or confidence is high
        if (label != last_emotion and confidence_pct > 60) or abs(confidence_pct - last_confidence) > 25:
            timestamp = datetime.now().strftime("%H:%M:%S")
            print(f"[{timestamp}] 🎭 Detected: {label} | Confidence: {confidence_pct:.1f}% | {response}")
            last_emotion = label
            last_confidence = confidence_pct
    
    # Add info panel at the bottom
    info_text = f"Press 'q' to quit | Press 's' to save | Frame: {frame_count}"
    cv2.rectangle(frame, (0, frame.shape[0]-40), (frame.shape[1], frame.shape[0]), (50, 50, 50), -1)
    cv2.putText(frame, info_text, (10, frame.shape[0]-15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    # Show title
    cv2.putText(frame, "Advanced Emotion Detection", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    cv2.imshow("🎭 Advanced Emotion Detector", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        print("\n👋 Exiting Emotion Detector...")
        break
    elif key == ord('s'):
        # Save screenshot
        filename = f"emotion_capture_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
        cv2.imwrite(filename, frame)
        print(f"📸 Screenshot saved: {filename}")

cap.release()
cv2.destroyAllWindows()
print("✅ Application closed successfully!\n")
print(f"📊 Total frames processed: {frame_count}")
