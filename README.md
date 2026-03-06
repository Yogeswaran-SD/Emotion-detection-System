# 🎭 Real-Time Emotion Detection System

An intelligent emotion detection system using TensorFlow/Keras and OpenCV that detects and responds to human emotions in real-time.

## 🌟 Features

### ✨ Enhanced Visual Feedback
- **Color-Coded Emotions**: Each emotion has a unique color for instant recognition
  - 😠 **Angry**: Red
  - 🤢 **Disgust**: Teal
  - 😨 **Fear**: Purple
  - 😊 **Happy**: Green
  - 😢 **Sad**: Blue
  - 😲 **Surprise**: Yellow
  - 😐 **Neutral**: Gray

### 💬 Intelligent Responses
The system provides contextual responses for each detected emotion:
- **Angry**: "Take a deep breath and relax 😤"
- **Disgust**: "Something bothering you? 🤢"
- **Fear**: "Stay calm, you're safe 😨"
- **Happy**: "Keep smiling! Happiness suits you! 😊"
- **Sad**: "Hope you feel better soon 😢"
- **Surprise**: "Wow! What surprised you? 😲"
- **Neutral**: "You seem calm and composed 😐"

### 📊 Confidence Scores
- Real-time confidence percentage for each emotion detection
- Console logging with timestamps for emotion changes
- Smart filtering to avoid spam (only logs significant changes)

### 🎯 User Experience
- Mirror-flipped camera view for natural interaction
- Face detection with bounding boxes
- "No face detected" indicator
- Clean info panel at the bottom
- Live emotion detection title overlay

## 🚀 How to Run

```bash
python detection.py
```

## ⌨️ Controls
- Press **'q'** to quit the application

## 📋 Requirements

```bash
pip install opencv-python tensorflow numpy
```

## 🧠 Model Information
- **Model File**: `emotion_model.hdf5`
- **Architecture**: CNN (Convolutional Neural Network)
- **Input Size**: 48x48 grayscale images
- **Output**: 7 emotion classes
- **Framework**: TensorFlow/Keras

## 📝 Console Output Example

```
============================================================
🎭 Real-Time Emotion Detection System
============================================================
Press 'q' to quit | Press 's' to speak emotion
============================================================

✅ Camera initialized. Starting detection...

[20:58:45] 🎭 Detected: Happy | Confidence: 87.3% | Keep smiling! Happiness suits you! 😊
[20:58:52] 🎭 Detected: Neutral | Confidence: 92.1% | You seem calm and composed 😐
[20:59:01] 🎭 Detected: Surprise | Confidence: 78.5% | Wow! What surprised you? 😲

👋 Exiting Emotion Detector...
✅ Application closed successfully!
```

## 🎨 Visual Features
1. **Face Rectangle**: Color changes based on detected emotion
2. **Emotion Label**: Shows emotion name and confidence percentage
3. **Response Message**: Displays contextual message below face
4. **Info Panel**: Dark panel at bottom with instructions
5. **Header**: "Live Emotion Detection" title at top

## 🔧 Technical Details
- **Camera Resolution**: 640x480 (optimized for performance)
- **Face Detection**: Haar Cascade Classifier
- **Emotion Recognition**: Deep Learning CNN Model
- **Frame Processing**: Real-time with minimal latency
- **Verbose Mode**: Disabled for cleaner output

## 📊 How It Works
1. Captures video from webcam
2. Converts frame to grayscale
3. Detects faces using Haar Cascade
4. Extracts face region and resizes to 48x48
5. Normalizes pixel values (0-1 range)
6. Feeds to CNN model for emotion prediction
7. Displays results with color-coded visualization and responses

## 🎯 Use Cases
- Mental health monitoring
- Customer sentiment analysis
- Interactive gaming
- Educational demonstrations
- User experience research
- Accessibility applications

## 📄 License
This project uses open-source libraries and a pre-trained emotion detection model.

---

**Developed with ❤️ using TensorFlow, OpenCV, and Python**
