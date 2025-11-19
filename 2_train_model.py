
"""
Speech Defect Detection - Model Training
Trains a CNN on mel spectrograms
"""

import os
import numpy as np
import pickle
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
import json


class SpeechDefectCNN:
    """CNN model for speech defect detection"""
    
    def __init__(self, input_shape=(64, 100, 1), num_classes=2):
        """
        Args:
            input_shape: Shape of input (height, width, channels)
            num_classes: Number of output classes
        """
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.model = self.build_model()
    
    def build_model(self):
        """Build CNN architecture"""
        model = models.Sequential([
            # Block 1: Conv + Pooling
            layers.Conv2D(32, (3, 3), activation='relu', padding='same', input_shape=self.input_shape),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Block 2: Conv + Pooling
            layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Block 3: Conv + Pooling
            layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Flatten and Dense layers
            layers.Flatten(),
            layers.Dense(256, activation='relu'),
            layers.Dropout(0.5),
            layers.Dense(128, activation='relu'),
            layers.Dropout(0.5),
            
            # Output layer
            layers.Dense(self.num_classes, activation='softmax')
        ])
        
        model.compile(
            optimizer='adam',
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        return model
    
    def train(self, X_train, y_train, X_val, y_val, epochs=50, batch_size=32):
        """
        Train the model
        
        Args:
            X_train, y_train: Training data
            X_val, y_val: Validation data
            epochs: Number of training epochs
            batch_size: Batch size
        
        Returns:
            history: Training history
        """
        # Define callbacks
        early_stop = keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True
        )
        
        reduce_lr = keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-7
        )
        
        checkpoint = keras.callbacks.ModelCheckpoint(
            'models/best_model.h5',
            monitor='val_accuracy',
            save_best_only=True
        )
        
        # Train
        history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=[early_stop, reduce_lr, checkpoint],
            verbose=1
        )
        
        return history


def main():
    """Main training function"""
    
    print("=" * 60)
    print("SPEECH DEFECT DETECTION - MODEL TRAINING")
    print("=" * 60)
    
    # Load data
    print("\n📂 Loading processed data...")
    if not os.path.exists('models/X.npy'):
        print("❌ ERROR: Run 1_prepare_data.py first!")
        return
    
    X = np.load('models/X.npy')
    y = np.load('models/y.npy')
    
    with open('models/labels.pkl', 'rb') as f:
        labels = pickle.load(f)
    
    print(f"✓ Loaded X: {X.shape}")
    print(f"✓ Loaded y: {y.shape}")
    print(f"✓ Labels: {labels}")
    
    # Split data
    print("\n🔀 Splitting data (80% train, 20% test)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )
    
    # Convert to one-hot encoding
    y_train_cat = keras.utils.to_categorical(y_train, num_classes=2)
    y_test_cat = keras.utils.to_categorical(y_test, num_classes=2)
    
    print(f"✓ Train: {X_train.shape}, {y_train_cat.shape}")
    print(f"✓ Test: {X_test.shape}, {y_test_cat.shape}")
    print(f"✓ Class distribution (train): {np.bincount(y_train)}")
    print(f"✓ Class distribution (test): {np.bincount(y_test)}")
    
    # Build and train model
    print("\n🧠 Building model...")
    cnn = SpeechDefectCNN(input_shape=(64, 100, 1), num_classes=2)
    
    print(cnn.model.summary())
    
    print("\n⏳ Training model...")
    history = cnn.train(
        X_train, y_train_cat,
        X_test, y_test_cat,
        epochs=50,
        batch_size=32
    )
    
    # Save model
    print("\n💾 Saving model...")
    cnn.model.save('models/speech_defect_model.h5')
    print("✓ Saved: models/speech_defect_model.h5")
    
    # Save training history
    with open('models/training_history.pkl', 'wb') as f:
        pickle.dump(history.history, f)
    print("✓ Saved: models/training_history.pkl")
    
    # Plot training curves
    print("\n📊 Plotting training history...")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    axes[0].plot(history.history['accuracy'], label='Train Accuracy', linewidth=2)
    axes[0].plot(history.history['val_accuracy'], label='Val Accuracy', linewidth=2)
    axes[0].set_title('Model Accuracy', fontsize=12, fontweight='bold')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Accuracy')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    axes[1].plot(history.history['loss'], label='Train Loss', linewidth=2)
    axes[1].plot(history.history['val_loss'], label='Val Loss', linewidth=2)
    axes[1].set_title('Model Loss', fontsize=12, fontweight='bold')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('output/training_history.png', dpi=100, bbox_inches='tight')
    plt.close()
    print("✓ Saved: output/training_history.png")
    
    print("\n✅ Training complete!")


if __name__ == '__main__':
    main()