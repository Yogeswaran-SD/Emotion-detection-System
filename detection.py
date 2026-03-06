import cv2
import numpy as np
import keras
from keras.models import load_model
import tensorflow as tf
from datetime import datetime

print("TensorFlow version:", tf.__version__)
print("=" * 60)
print("🎭 Real-Time Emotion Detection System")
print("=" * 60)
print("Press 'q' to quit")
print("=" * 60)

# load model
model = load_model("emotion_model.hdf5")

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

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

cap = cv2.VideoCapture(0)

# Set camera resolution for better performance
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

last_emotion = None
last_confidence = 0

print("\n✅ Camera initialized. Starting detection...\n")

while True:
    ret, frame = cap.read()
    if not ret:
        print("❌ Failed to capture frame from camera")
        break

    # Flip frame for mirror effect
    frame = cv2.flip(frame, 1)
    
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    if len(faces) == 0:
        # Show "No face detected" message
        cv2.putText(frame, "No face detected", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    
    for (x, y, w, h) in faces:
        roi = gray[y:y+h, x:x+w]
        roi = cv2.resize(roi, (48, 48))
        roi = roi / 255.0
        roi = np.reshape(roi, (1, 48, 48, 1))

        # Get prediction with verbose=0 to suppress output
        prediction = model.predict(roi, verbose=0)
        emotion_idx = np.argmax(prediction)
        label = emotion_labels[emotion_idx]
        confidence = prediction[0][emotion_idx] * 100
        
        # Get emotion color
        color = emotion_colors.get(label, (0, 255, 0))
        
        # Draw face rectangle with emotion-specific color
        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 3)
        
        # Draw emotion label with confidence
        label_text = f"{label} ({confidence:.1f}%)"
        cv2.putText(frame, label_text, (x, y-15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        
        # Get emotion response
        response = emotion_responses.get(label, "")
        
        # Display response below the face
        cv2.putText(frame, response, (x, y+h+25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        
        # Print to console when emotion changes or confidence is high
        if label != last_emotion or abs(confidence - last_confidence) > 20:
            timestamp = datetime.now().strftime("%H:%M:%S")
            print(f"[{timestamp}] 🎭 Detected: {label} | Confidence: {confidence:.1f}% | {response}")
            last_emotion = label
            last_confidence = confidence
    
    # Add info panel at the bottom
    info_text = "Press 'q' to quit"
    cv2.rectangle(frame, (0, frame.shape[0]-40), (frame.shape[1], frame.shape[0]), (50, 50, 50), -1)
    cv2.putText(frame, info_text, (10, frame.shape[0]-15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    # Show FPS counter
    cv2.putText(frame, "Live Emotion Detection", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    cv2.imshow("🎭 Emotion Detector", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        print("\n👋 Exiting Emotion Detector...")
        break

cap.release()
cv2.destroyAllWindows()
print("✅ Application closed successfully!\n")