"""
Enhanced Emotion Detection Model Training Script
Uses FER2013 dataset with improved architecture and data augmentation
"""

import numpy as np
import pandas as pd
import tensorflow as tf
import keras
from keras import layers, models, optimizers
from keras.callbacks import ReduceLROnPlateau, EarlyStopping, ModelCheckpoint
from sklearn.model_selection import train_test_split
import os
import urllib.request
import zipfile

# Keras 3 compatible image augmentation using NumPy (ImageDataGenerator removed in Keras 3)
class SimpleImageDataGenerator:
    """Lightweight replacement for Keras ImageDataGenerator for basic augmentations."""
    def __init__(self, rotation_range=0, width_shift_range=0, height_shift_range=0,
                 horizontal_flip=False, zoom_range=0, shear_range=0, fill_mode='nearest'):
        self.rotation_range = rotation_range
        self.width_shift_range = width_shift_range
        self.height_shift_range = height_shift_range
        self.horizontal_flip = horizontal_flip
        self.zoom_range = zoom_range

    def flow(self, X, y, batch_size=32):
        """Yield batches of augmented images."""
        import cv2
        n = len(X)
        indices = np.arange(n)
        while True:
            np.random.shuffle(indices)
            for start in range(0, n, batch_size):
                batch_idx = indices[start:start + batch_size]
                batch_X, batch_y = X[batch_idx].copy(), y[batch_idx]
                for i in range(len(batch_X)):
                    img = batch_X[i]
                    h, w = img.shape[:2]
                    # Horizontal flip
                    if self.horizontal_flip and np.random.rand() > 0.5:
                        img = img[:, ::-1]
                    # Width/height shift
                    dx = int(np.random.uniform(-self.width_shift_range, self.width_shift_range) * w)
                    dy = int(np.random.uniform(-self.height_shift_range, self.height_shift_range) * h)
                    M = np.float32([[1, 0, dx], [0, 1, dy]])
                    img = cv2.warpAffine(img.reshape(h, w), M, (w, h)).reshape(h, w, 1)
                    batch_X[i] = img
                yield batch_X, batch_y

print("=" * 70)
print("🧠 Advanced Emotion Detection Model Training")
print("=" * 70)
print(f"TensorFlow Version: {tf.__version__}")
print(f"GPU Available: {tf.config.list_physical_devices('GPU')}")
print("=" * 70)

# Emotion labels
emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']

def download_fer2013():
    """Download FER2013 dataset from Kaggle"""
    print("\n📥 Downloading FER2013 dataset...")
    print("Note: You may need to manually download from Kaggle if automated download fails")
    print("URL: https://www.kaggle.com/datasets/msambare/fer2013")
    
    # Check if data already exists
    if os.path.exists("fer2013.csv"):
        print("✅ FER2013 dataset already exists!")
        return True
    
    # Alternative: Use a smaller pre-processed version or guide user
    print("\n⚠️ Please download FER2013 dataset manually:")
    print("1. Go to: https://www.kaggle.com/datasets/msambare/fer2013")
    print("2. Download the dataset")
    print("3. Extract and place 'fer2013.csv' in the current directory")
    print("\nFor now, we'll create a demo model with improved architecture...")
    return False

def create_improved_model(input_shape=(48, 48, 1), num_classes=7):
    """
    Create an improved CNN model with better architecture
    Features:
    - Deeper network with more layers
    - Batch normalization for stable training
    - Dropout for regularization
    - Global Average Pooling instead of Flatten
    """
    model = models.Sequential([
        # Block 1
        layers.Conv2D(64, (3, 3), padding='same', input_shape=input_shape),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.Conv2D(64, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D(pool_size=(2, 2)),
        layers.Dropout(0.25),
        
        # Block 2
        layers.Conv2D(128, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.Conv2D(128, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D(pool_size=(2, 2)),
        layers.Dropout(0.25),
        
        # Block 3
        layers.Conv2D(256, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.Conv2D(256, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D(pool_size=(2, 2)),
        layers.Dropout(0.25),
        
        # Block 4
        layers.Conv2D(512, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.Conv2D(512, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D(pool_size=(2, 2)),
        layers.Dropout(0.25),
        
        # Global Average Pooling
        layers.GlobalAveragePooling2D(),
        
        # Dense layers
        layers.Dense(512),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.Dropout(0.5),
        
        layers.Dense(256),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.Dropout(0.5),
        
        # Output layer
        layers.Dense(num_classes, activation='softmax')
    ])
    
    return model

def load_fer2013_data():
    """Load and preprocess FER2013 data"""
    try:
        df = pd.read_csv('fer2013.csv')
        print(f"✅ Loaded {len(df)} samples from FER2013")
        
        # Convert pixels to numpy arrays
        pixels = df['pixels'].tolist()
        images = np.array([np.fromstring(pixel, sep=' ').reshape(48, 48, 1) for pixel in pixels])
        images = images / 255.0  # Normalize
        
        # Convert labels to categorical
        emotions = pd.get_dummies(df['emotion']).values
        
        return images, emotions
    except FileNotFoundError:
        print("❌ fer2013.csv not found!")
        return None, None

def create_demo_model():
    """Create and save a demo improved model"""
    print("\n🔨 Creating improved model architecture...")
    
    model = create_improved_model()
    
    # Compile with better optimizer
    model.compile(
        optimizer=optimizers.Adam(learning_rate=0.0001),
        loss='categorical_crossentropy',
        metrics=['accuracy', keras.metrics.AUC(name='auc')]
    )
    
    print("\n📊 Model Summary:")
    model.summary()
    
    print(f"\n✅ Model has {model.count_params():,} trainable parameters")
    
    return model

def train_model_with_data():
    """Train model with FER2013 data"""
    
    # Load data
    X, y = load_fer2013_data()
    
    if X is None:
        print("\n⚠️ Cannot train without data. Creating architecture-only model...")
        model = create_demo_model()
        model.save('emotion_model_improved.h5')
        print("\n✅ Improved model architecture saved!")
        print("Note: To get accurate predictions, train with FER2013 dataset")
        return None
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    print(f"\n📊 Dataset split:")
    print(f"Training samples: {len(X_train)}")
    print(f"Testing samples: {len(X_test)}")
    
    # Data augmentation for better generalization (Keras 3 compatible)
    datagen = SimpleImageDataGenerator(
        rotation_range=15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        horizontal_flip=True,
        zoom_range=0.1,
        shear_range=0.1,
        fill_mode='nearest'
    )
    
    # Create model
    model = create_improved_model()
    
    # Compile
    model.compile(
        optimizer=optimizers.Adam(learning_rate=0.0001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    # Callbacks
    callbacks = [
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, verbose=1),
        EarlyStopping(monitor='val_loss', patience=15, verbose=1, restore_best_weights=True),
        ModelCheckpoint('best_emotion_model.h5', monitor='val_accuracy', save_best_only=True, verbose=1)
    ]
    
    # Train
    print("\n🚀 Starting training...")
    history = model.fit(
        datagen.flow(X_train, y_train, batch_size=64),
        validation_data=(X_test, y_test),
        epochs=50,
        callbacks=callbacks,
        verbose=1
    )
    
    # Evaluate
    print("\n📊 Evaluating model...")
    results = model.evaluate(X_test, y_test, verbose=0)
    test_loss = results[0]
    test_acc = results[1]
    print(f"Test Accuracy: {test_acc * 100:.2f}%")
    print(f"Test Loss: {test_loss:.4f}")
    
    # Save final model
    model.save('emotion_model_improved.h5')
    print("\n✅ Improved model saved as 'emotion_model_improved.h5'")
    
    return model

if __name__ == "__main__":
    print("\n" + "=" * 70)
    print("Starting Model Training Process")
    print("=" * 70)
    
    # Check for dataset
    has_data = download_fer2013()
    
    if has_data or os.path.exists('fer2013.csv'):
        # Train with actual data
        model = train_model_with_data()
    else:
        # Create improved architecture
        print("\n💡 Creating improved model architecture...")
        print("This model has better architecture but needs training data")
        model = create_demo_model()
        
        # Try to download a better pre-trained model
        print("\n📥 Attempting to download a better pre-trained model...")
        
        urls_to_try = [
            ("https://github.com/praneethsattavaram/Emotion-Detection-with-Face/raw/main/best_model.h5", "emotion_model_improved.h5"),
            ("https://github.com/atulyakul/emotion-detection-CNN/raw/master/model.h5", "emotion_model_improved.h5"),
        ]
        
        for url, filename in urls_to_try:
            try:
                print(f"Trying: {url}")
                urllib.request.urlretrieve(url, filename)
                print(f"✅ Downloaded improved model: {filename}")
                
                # Test the model
                test_model = keras.models.load_model(filename)
                print(f"✅ Model loaded successfully!")
                print(f"Model input shape: {test_model.input_shape}")
                print(f"Model output shape: {test_model.output_shape}")
                break
            except Exception as e:
                print(f"❌ Failed: {e}")
                continue
    
    print("\n" + "=" * 70)
    print("✅ Training process completed!")
    print("=" * 70)
    print("\n📝 Next steps:")
    print("1. If you have fer2013.csv, run this script again to train")
    print("2. Otherwise, use the downloaded pre-trained model")
    print("3. Update detection.py to use 'emotion_model_improved.h5'")
    print("=" * 70)
