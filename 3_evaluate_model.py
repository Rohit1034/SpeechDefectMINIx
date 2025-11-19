"""
Speech Defect Detection - Model Evaluation
Evaluates model performance on test data
"""

import os
import numpy as np
import pickle
import matplotlib.pyplot as plt
from sklearn.metrics import ( classification_report, confusion_matrix, roc_curve, auc, roc_auc_score)
import seaborn as sns
import tensorflow as tf
from sklearn.model_selection import train_test_split


def main():
    """Evaluate model"""
    
    print("=" * 60)
    print("SPEECH DEFECT DETECTION - MODEL EVALUATION")
    print("=" * 60)
    
    # Load data
    print("\n📂 Loading data...")
    X = np.load('models/X.npy')
    y = np.load('models/y.npy')
    
    with open('models/labels.pkl', 'rb') as f:
        labels = pickle.load(f)
    
    # Split data (same as training)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )
    
    # Load model
    print("\n🧠 Loading trained model...")
    model = tf.keras.models.load_model('models/speech_defect_model.h5')
    print("✓ Model loaded")
    
    # Evaluate on test set
    print("\n📊 Evaluating on test set...")
    test_loss, test_acc = model.evaluate(X_test, tf.keras.utils.to_categorical(y_test, 2), verbose=0)
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_acc:.4f} ({test_acc*100:.2f}%)")
    
    # Get predictions
    y_pred_probs = model.predict(X_test, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)
    
    # Classification report
    print("\n" + "=" * 60)
    print("CLASSIFICATION REPORT")
    print("=" * 60)
    print(classification_report(y_test, y_pred, target_names=labels))
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    
    print("\nConfusion Matrix:")
    print(cm)
    
    # Plot confusion matrix
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=labels, yticklabels=labels,
                cbar_kws={'label': 'Count'})
    plt.title('Confusion Matrix', fontweight='bold', fontsize=14)
    plt.ylabel('Actual', fontsize=12)
    plt.xlabel('Predicted', fontsize=12)
    plt.tight_layout()
    plt.savefig('output/confusion_matrix.png', dpi=100, bbox_inches='tight')
    plt.close()
    print("\n✓ Saved: output/confusion_matrix.png")
    
    # ROC curve
    fpr, tpr, _ = roc_curve(y_test, y_pred_probs[:, 1])
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Classifier')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title('ROC Curve', fontweight='bold', fontsize=14)
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('output/roc_curve.png', dpi=100, bbox_inches='tight')
    plt.close()
    print("✓ Saved: output/roc_curve.png")
    
    print("\n✅ Evaluation complete!")


if __name__ == '__main__':
    main()