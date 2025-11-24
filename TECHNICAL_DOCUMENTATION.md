## 🎓 SPEECH DEFECT DETECTION PROJECT - COMPLETE TECHNICAL DOCUMENTATION

**For Evaluation Tomorrow**

---

## TABLE OF CONTENTS
1. Project Overview
2. Architecture Details
3. Activation Functions & Components
4. Training Process
5. Data Pipeline
6. Model Performance
7. Evaluation Metrics
8. Key Technical Terms

---

## 1. PROJECT OVERVIEW

### Problem Statement
Binary classification of speech as:
- **Class 0: Healthy** (normal speech)
- **Class 1: Dysarthric** (speech defect)

### Solution Approach
- **Input:** WAV audio files (16 kHz, 16-bit PCM)
- **Feature Extraction:** Mel-spectrograms (64 bins × 100 frames)
- **Model:** Convolutional Neural Network (CNN)
- **Output:** Binary probability [healthy%, dysarthric%]

### Dataset
```
Total samples:      18,005 mel-spectrograms
├─ Healthy:        11,828 (65.7%)
├─ Dysarthric:      6,177 (34.3%)
├─ Train-Test Split: 80-20 (stratified)
└─ Source: TORGO dataset (F_Con, F_Dys, M_Con, M_Dys folders)
```

---

## 2. ARCHITECTURE DETAILS

### Model Type: Lightweight CNN
```
Sequential Model
└─ Total Parameters: 3,272,706 (12.48 MB)
└─ Trainable Parameters: 3,272,258
└─ Non-trainable: 448 (batch norm params)
```

### Complete Architecture

```
┌─────────────────────────────────────────────────────────────┐
│ INPUT LAYER                                                 │
│ Shape: (None, 64, 100, 1)                                   │
│ - 64: Mel-frequency bins                                    │
│ - 100: Time frames (≈1 second)                              │
│ - 1: Single channel (mono)                                  │
└────────────────────┬────────────────────────────────────────┘
                     ↓
┌─────────────────────────────────────────────────────────────┐
│ BLOCK 1: Feature Extraction (Low-level Features)            │
├─────────────────────────────────────────────────────────────┤
│ Conv2D                                                      │
│ ├─ Filters: 32                                              │
│ ├─ Kernel size: (3, 3)                                      │
│ ├─ Activation: ReLU                                         │
│ ├─ Padding: 'same' → Output shape: (64, 100, 32)           │
│ ├─ Parameters: 32 × 3 × 3 × 1 + 32 = 320                   │
│ └─ Purpose: Detect edges, transitions, local patterns      │
│                                                             │
│ BatchNormalization                                          │
│ ├─ Parameters: 128 (4 × 32 channels)                        │
│ └─ Purpose: Normalize activation values, improve training  │
│                                                             │
│ MaxPooling2D                                                │
│ ├─ Pool size: (2, 2)                                        │
│ ├─ Output shape: (32, 50, 32) → Reduce by 50%             │
│ └─ Purpose: Keep strongest features, reduce computation    │
│                                                             │
│ Dropout                                                     │
│ ├─ Rate: 0.25 (25% neurons dropped)                         │
│ └─ Purpose: Prevent overfitting during training            │
└────────────────────┬────────────────────────────────────────┘
                     ↓
┌─────────────────────────────────────────────────────────────┐
│ BLOCK 2: Feature Extraction (Mid-level Features)            │
├─────────────────────────────────────────────────────────────┤
│ Conv2D(64, (3, 3), 'relu', 'same')                          │
│ ├─ Output shape: (32, 50, 64)                               │
│ └─ Parameters: 64 × 3 × 3 × 32 + 64 = 18,496               │
│                                                             │
│ BatchNormalization → Dropout(0.25)                          │
│ MaxPooling2D(2, 2) → Output shape: (16, 25, 64)            │
└────────────────────┬────────────────────────────────────────┘
                     ↓
┌─────────────────────────────────────────────────────────────┐
│ BLOCK 3: Feature Extraction (High-level Features)           │
├─────────────────────────────────────────────────────────────┤
│ Conv2D(128, (3, 3), 'relu', 'same')                         │
│ ├─ Output shape: (16, 25, 128)                              │
│ └─ Parameters: 128 × 3 × 3 × 64 + 128 = 73,856             │
│                                                             │
│ BatchNormalization → Dropout(0.25)                          │
│ MaxPooling2D(2, 2) → Output shape: (8, 12, 128)            │
└────────────────────┬────────────────────────────────────────┘
                     ↓
┌─────────────────────────────────────────────────────────────┐
│ FLATTEN                                                     │
│ Output shape: (12,288) ← 8 × 12 × 128                      │
└────────────────────┬────────────────────────────────────────┘
                     ↓
┌─────────────────────────────────────────────────────────────┐
│ DENSE LAYER 1: Classification (Global Features)             │
├─────────────────────────────────────────────────────────────┤
│ Dense(256, activation='relu')                               │
│ ├─ Parameters: 256 × 12,288 + 256 = 3,145,984              │
│ ├─ Activation: ReLU (Rectified Linear Unit)                │
│ │  Formula: f(x) = max(0, x)                                │
│ │  Purpose: Introduce non-linearity, enable deep learning  │
│ └─ Output shape: (256,)                                     │
│                                                             │
│ Dropout(0.5)                                                │
│ └─ Purpose: Heavy dropout for classification layer         │
└────────────────────┬────────────────────────────────────────┘
                     ↓
┌─────────────────────────────────────────────────────────────┐
│ DENSE LAYER 2: Feature Compression                          │
├─────────────────────────────────────────────────────────────┤
│ Dense(128, activation='relu')                               │
│ ├─ Parameters: 128 × 256 + 128 = 32,896                    │
│ └─ Output shape: (128,)                                     │
│                                                             │
│ Dropout(0.5)                                                │
└────────────────────┬────────────────────────────────────────┘
                     ↓
┌─────────────────────────────────────────────────────────────┐
│ OUTPUT LAYER: Classification Head                           │
├─────────────────────────────────────────────────────────────┤
│ Dense(2, activation='softmax')                              │
│ ├─ Parameters: 2 × 128 + 2 = 258                            │
│ ├─ Activation: Softmax                                      │
│ │  Formula: σ(z)ᵢ = eᶻⁱ / Σⱼ eᶻʲ                            │
│ │  Purpose: Convert logits to probabilities (sum = 100%)    │
│ ├─ Output shape: (2,)                                       │
│ │  [probability_healthy, probability_dysarthric]            │
│ └─ Classes: Healthy, Dysarthric                             │
└─────────────────────────────────────────────────────────────┘
```

### Parameter Breakdown
```
Convolutional Layers:      92,672 parameters
  ├─ Conv2D Block 1:          320
  ├─ Conv2D Block 2:       18,496
  └─ Conv2D Block 3:       73,856

Batch Normalization Layers:   896 parameters
  ├─ Block 1:               128
  ├─ Block 2:               256
  └─ Block 3:               512

Dense Layers:          3,179,136 parameters
  ├─ Dense(256):         3,145,984
  ├─ Dense(128):            32,896
  └─ Output Dense(2):          258

TOTAL:                 3,272,706 parameters
```

---

## 3. ACTIVATION FUNCTIONS & COMPONENTS

### ✅ ReLU (Rectified Linear Unit)
**Where used:** Conv2D, Dense layers (hidden layers)

**Formula:**
```
f(x) = max(0, x)
```

**Graph:**
```
      y
      │     /
      │    /
      │   /
  ────┼──/─────── x
     0│ /
      │/
      
For x < 0: output = 0
For x ≥ 0: output = x
```

**Why ReLU?**
- ✓ Introduces non-linearity (models complex patterns)
- ✓ Computationally efficient
- ✓ Prevents vanishing gradient problem
- ✓ Sparse activation (many neurons output 0)
- ✓ Standard for CNNs

**Advantages:**
- Fast to compute
- Works well for image data (mel-spectrograms are images!)
- Allows deep networks to train effectively

---

### ✅ Softmax (Output Layer)
**Where used:** Final classification layer (2 units)

**Formula:**
```
σ(z)ᵢ = eᶻⁱ / (eᶻ⁰ + eᶻ¹)
```

**Example:**
```
Raw logits from Dense(128):     [2.1, -0.5]
↓
Apply Softmax:
eᶻ⁰ = e^2.1 = 8.17
eᶻ¹ = e^(-0.5) = 0.61
Sum = 8.78

Probabilities:
Healthy:    8.17 / 8.78 = 93.1%
Dysarthric: 0.61 / 8.78 = 6.9%
```

**Why Softmax?**
- ✓ Converts logits to probabilities (0-1 range)
- ✓ All probabilities sum to 100%
- ✓ Standard for multi-class classification
- ✓ Interpretable output

---

### ✅ Batch Normalization
**Where used:** After each Conv2D layer

**What it does:**
```
Input: x₁, x₂, x₃, ..., xₙ
       ↓
Normalize: (xᵢ - mean) / sqrt(variance + ε)
       ↓
Scale & Shift: γ(normalized) + β
       ↓
Output: Normalized batch
```

**Benefits:**
- Reduces internal covariate shift
- Allows higher learning rates
- Acts as regularization
- Speeds up training
- Reduces sensitivity to weight initialization

---

### ✅ Dropout
**Where used:** After each pooling layer and dense layers

**Parameters:**
```
Block 1-3: Dropout(0.25) - Drop 25% of neurons
Dense layers: Dropout(0.5) - Drop 50% of neurons

Why 0.5 for dense? Dense layers are more prone to 
overfitting, so heavier dropout helps.
```

**How it works:**
```
During Training:
Input neurons:  [1.2, 0.8, 2.1, 1.5]
Randomly drop:  [1.2, ✗, 2.1, ✗]
Scale remaining: [1.2×(1/0.75), 2.1×(1/0.75)]
                = [1.6, 2.8]

During Testing: Use ALL neurons (no dropout)
```

**Why Dropout?**
- Prevents co-adaptation of neurons
- Reduces overfitting
- Ensemble effect (like training many models)
- Improves generalization

---

### ✅ Max Pooling
**Where used:** After each Conv2D block

**Parameters:**
```
Pool size: (2, 2)
Stride: Implicitly 2 (same as pool size)
```

**How it works:**
```
Input (4×4):          Max Pooling (2×2):
┌─────────────┐       ┌──────┐
│ 1 2 │ 3 4   │       │ 2  4 │
│ 1 2 │ 3 4   │ →     │ 3  4 │
├─────────────┤       └──────┘
│ 1 2 │ 3 4   │
│ 1 2 │ 3 4   │
└─────────────┘

Take maximum from each 2×2 window
```

**Benefits:**
- Reduces spatial dimensions (faster computation)
- Extracts dominant features
- Provides translation invariance
- Reduces parameters (overfitting prevention)

---

## 4. TRAINING PROCESS

### Compilation
```python
model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)
```

### Optimizer: Adam
**Full name:** Adaptive Moment Estimation

**What it does:**
- Combines momentum and adaptive learning rates
- Maintains exponential moving average of gradients (first moment)
- Maintains exponential moving average of squared gradients (second moment)
- Updates parameters automatically

**Parameters:**
```
Default learning rate: 0.001
Beta1 (first moment): 0.9
Beta2 (second moment): 0.999
Epsilon: 1e-7
```

**Why Adam?**
- Fast convergence
- Robust to different scales of gradients
- Works well for deep networks
- Standard optimizer for neural networks

---

### Loss Function: Categorical Crossentropy
**Used for:** Multi-class classification (2 classes here)

**Formula:**
```
Loss = -Σ yᵢ × log(ŷᵢ)

y = [1, 0]  ← true label (one-hot encoded)
ŷ = [0.9, 0.1] ← predicted probability

Loss = -(1 × log(0.9) + 0 × log(0.1))
     = -(-0.105) = 0.105
```

**Why Categorical Crossentropy?**
- Standard for multi-class classification
- Punishes confident wrong predictions heavily
- Differentiable (enables backpropagation)

---

### Training Configuration
```python
history = model.fit(
    X_train, y_train_cat,           # Training data (14,404 samples)
    validation_data=(X_test, y_test_cat),  # Test data (3,601 samples)
    epochs=50,                      # Maximum 50 iterations through data
    batch_size=32,                  # Process 32 samples at a time
    callbacks=[
        EarlyStopping(...),         # Stop if no improvement
        ReduceLROnPlateau(...),     # Reduce learning rate on plateau
        ModelCheckpoint(...)        # Save best model
    ],
    verbose=1                       # Print progress
)
```

### Training Steps
```
1 Epoch = 1 pass through entire training data
Number of batches per epoch = 14,404 / 32 ≈ 450

Each step:
  1. Forward pass: Input → Model → Output
  2. Calculate loss
  3. Backward pass: Calculate gradients
  4. Update weights: weights = weights - learning_rate × gradients
  5. Repeat for next batch
```

---

### Callbacks (Training Control)

#### Early Stopping
```python
EarlyStopping(
    monitor='val_loss',      # Watch validation loss
    patience=10,             # Stop if no improvement for 10 epochs
    restore_best_weights=True  # Restore weights of best epoch
)
```
**Purpose:** Prevent overfitting, save time

#### Learning Rate Reduction
```python
ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.5,              # Multiply learning rate by 0.5
    patience=5,              # Wait 5 epochs before reducing
    min_lr=1e-7              # Don't go below 1e-7
)
```
**Purpose:** Fine-tune at end of training, escape plateaus

#### Model Checkpoint
```python
ModelCheckpoint(
    'models/best_model.h5',
    monitor='val_accuracy',
    save_best_only=True     # Save only if better than previous
)
```
**Purpose:** Save best model during training

---

### Data Preparation

#### One-Hot Encoding
```python
y_train = [0, 1, 0, 1, ...]  # Original labels
                 ↓
y_train_cat = [[1, 0],       # Healthy → [1, 0]
               [0, 1],       # Dysarthric → [0, 1]
               [1, 0],
               [0, 1], ...]
```
**Why?** Required for categorical_crossentropy loss function

#### Train-Test Split
```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,           # 20% for testing
    random_state=42,         # Reproducibility
    stratify=y               # Maintain class distribution
)

Result:
├─ Training: 14,404 samples (80%)
├─ Testing: 3,601 samples (20%)
└─ Each set has 65.7% healthy, 34.3% dysarthric
```

---

## 5. DATA PIPELINE

### Step 1: Audio Loading (1_prepare_data.py)
```
WAV files (16 kHz, 16-bit PCM)
  ↓
Load at 16kHz, up to 5 seconds
  ↓
Get mono audio signal: y[0, 1, 2, ..., 80000]
```

### Step 2: Mel-Spectrogram Extraction
```
Audio signal y
  ↓
Short-Time Fourier Transform (STFT):
├─ Window size (n_fft): 1024 samples (25.6ms)
├─ Hop length: 160 samples (10ms)
└─ Result: Complex-valued matrix

Power spectrogram:
├─ Take absolute value squared: |STFT|²
└─ Result: Real-valued, non-negative

Mel-scale conversion:
├─ Human hearing is non-linear
├─ Focus on differences in low frequencies
├─ Group frequencies into 64 mel-bins
└─ Result: Mel spectrogram

Log-scale conversion (dB):
├─ Human hearing is logarithmic
├─ Formula: 20 × log₁₀(power)
└─ Result: Values in dB (more interpretable)

Normalization:
├─ Min-max scaling: (x - min) / (max - min)
├─ Range: [0, 1]
└─ Result: Normalized to consistent scale

Padding/Truncation:
├─ Target shape: (64, 100)
├─ Pad with zeros if too short
├─ Truncate if too long
└─ Result: Fixed-size input
```

### Step 3: Dataset Organization
```
Healthy class (y=0):
├─ F_Con (Female Control)
├─ M_Con (Male Control)
└─ Label: 0

Dysarthric class (y=1):
├─ F_Dys (Female Dysarthric)
├─ M_Dys (Male Dysarthric)
└─ Label: 1

Result: X.npy (18,005, 64, 100, 1) and y.npy (18,005,)
```

---

## 6. MODEL PERFORMANCE

### Overall Metrics
```
Training Accuracy:  99.73%
Test Accuracy:      ~99.5% (from diagnostic)

Precision:          High (few false positives)
Recall:             High (few false negatives)
F1-Score:           High (balanced precision-recall)
```

### Per-Class Performance
```
HEALTHY CLASS (Class 0):
├─ Samples: 11,828 (training)
├─ Accuracy: 99.80%
├─ Confidence: 99.82%
└─ Interpretation: Model correctly identifies healthy speech

DYSARTHRIC CLASS (Class 1):
├─ Samples: 6,177 (training)
├─ Accuracy: 99.61%
├─ Confidence: 99.60%
└─ Interpretation: Model correctly identifies dysarthric speech
```

---

## 7. EVALUATION METRICS

### Confusion Matrix
```
                  Predicted
                Healthy  Dysarthric
Actual ├─ Healthy    TP        FN
       └─ Dysarthric FP        TN

TP (True Positive):   Model correctly predicted healthy
TN (True Negative):   Model correctly predicted dysarthric
FP (False Positive):  Wrongly predicted as healthy
FN (False Negative):  Wrongly predicted as dysarthric
```

### Classification Metrics

**Precision:**
```
Precision = TP / (TP + FP)
Interpretation: Of all predictions as "healthy", 
                how many were actually healthy?
Range: 0-1 (higher is better)
```

**Recall (Sensitivity):**
```
Recall = TP / (TP + FN)
Interpretation: Of all actual healthy samples,
                how many did we correctly identify?
Range: 0-1 (higher is better)
```

**F1-Score:**
```
F1 = 2 × (Precision × Recall) / (Precision + Recall)
Interpretation: Harmonic mean of precision and recall
Range: 0-1 (higher is better)
```

**Accuracy:**
```
Accuracy = (TP + TN) / (TP + TN + FP + FN)
Interpretation: Overall correctness of predictions
Range: 0-1 (higher is better)
```

### ROC-AUC Curve
```
ROC = Receiver Operating Characteristic
AUC = Area Under Curve

Plot: True Positive Rate (TPR) vs False Positive Rate (FPR)

AUC Interpretation:
├─ 0.9-1.0: Excellent
├─ 0.8-0.9: Good
├─ 0.7-0.8: Fair
├─ 0.6-0.7: Poor
└─ 0.5: Random guessing

Your model: Expected ~0.99 (excellent)
```

---

## 8. KEY TECHNICAL TERMS

### Machine Learning Concepts

| Term | Definition | In Your Project |
|------|-----------|-----------------|
| **Supervised Learning** | Learning from labeled data | You have labels (healthy/dysarthric) |
| **Classification** | Predicting categories | Predicting healthy or dysarthric |
| **Binary Classification** | 2 classes | Healthy vs Dysarthric |
| **CNN** | Convolutional Neural Network | Your model architecture |
| **Feature Extraction** | Deriving important features | Mel-spectrogram extraction |
| **Backpropagation** | Gradient-based learning | How weights are updated |
| **Overfitting** | Model memorizes training data | Prevented using dropout, early stopping |
| **Generalization** | Model works on unseen data | Your model generalizes well |

### Hyperparameters

| Hyperparameter | Value | Impact |
|---|---|---|
| **Learning rate** | 0.001 (Adam default) | Controls step size in weight updates |
| **Batch size** | 32 | Samples processed before weight update |
| **Epochs** | 50 (with early stopping) | Number of passes through data |
| **Dropout rates** | 0.25, 0.5 | Prevents overfitting |
| **Conv filters** | 32, 64, 128 | Extract different features |
| **Kernel size** | 3×3 | Size of convolutional filter |

### Data-Related Terms

| Term | Definition | Your Project |
|---|---|---|
| **Mel-Spectrogram** | Frequency representation | Input features (64×100) |
| **Normalization** | Scale to [0,1] range | Applied to mel-spectrograms |
| **Stratification** | Maintain class ratios | 65.7% healthy in train and test |
| **One-hot encoding** | Convert labels to vectors | [1,0] for healthy, [0,1] for dysarthric |
| **Train-test split** | Divide data 80-20 | Avoid data leakage |

---

## 9. ANSWERS TO LIKELY EVALUATION QUESTIONS

### Q1: What is the model architecture?
**A:** 3-layer CNN with batch normalization and dropout. Input: mel-spectrograms (64×100×1). Output: binary classification (healthy/dysarthric).

### Q2: Why use CNNs for audio?
**A:** Audio → Mel-spectrogram converts it to 2D image. CNNs excel at learning spatial patterns in images. Efficient at capturing local patterns (filters).

### Q3: What activation functions are used?
**A:** 
- **ReLU** in convolutional and first two dense layers (introduce non-linearity)
- **Softmax** in output layer (convert to probabilities)

### Q4: Why ReLU specifically?
**A:** ReLU(x) = max(0, x). It's computationally efficient, solves vanishing gradient problem, standard for CNNs, creates sparse representations.

### Q5: How does softmax work?
**A:** Converts logits to probabilities summing to 100% using exponential function: σ(z)ᵢ = eᶻⁱ / Σeᶻⁱ

### Q6: What's batch normalization doing?
**A:** Normalizes layer inputs to each batch, reduces internal covariate shift, allows higher learning rates, acts as regularization, speeds training.

### Q7: Why use dropout?
**A:** Prevents overfitting by randomly dropping neurons during training (0.25 in conv blocks, 0.5 in dense layers). Creates ensemble effect.

### Q8: What optimizer is used?
**A:** Adam (Adaptive Moment Estimation). Combines momentum with adaptive learning rates. More efficient than SGD, standard for deep learning.

### Q9: What loss function?
**A:** Categorical Crossentropy. Standard for multi-class classification. Punishes confident wrong predictions heavily.

### Q10: How is overfitting prevented?
**A:**
1. **Dropout** - Random neuron deactivation
2. **Early Stopping** - Stop if validation loss doesn't improve
3. **ReduceLROnPlateau** - Lower learning rate on plateaus
4. **Batch Normalization** - Regularization effect

### Q11: What's the training-test split?
**A:** 80% training (14,404 samples), 20% testing (3,601 samples). Stratified to maintain class distribution (65.7% healthy in both).

### Q12: How many parameters?
**A:** 3,272,706 total. Breakdown:
- Conv layers: 92,672
- Batch norm: 896
- Dense layers: 3,179,136

---

## 10. TECHNICAL DIAGRAM

```
┌──────────────────────────────────────────────────────────────┐
│                    DATA PIPELINE                            │
├──────────────────────────────────────────────────────────────┤
│                                                              │
│ Audio Files (WAV, 16kHz)                                     │
│       ↓                                                      │
│ Load & Preprocessing (1_prepare_data.py)                    │
│       ↓                                                      │
│ Mel-Spectrogram Extraction                                   │
│ (64 mel-bins × 100 time frames × 1 channel)                 │
│       ↓                                                      │
│ Normalize to [0, 1]                                          │
│       ↓                                                      │
│ X.npy: (18005, 64, 100, 1)  |  y.npy: (18005,)              │
│ (18,005 samples)             |  (labels: 0 or 1)            │
│                              ↓                               │
└──────────────────────────────────────────────────────────────┘
                               ↓
┌──────────────────────────────────────────────────────────────┐
│                   TRAINING PIPELINE                         │
├──────────────────────────────────────────────────────────────┤
│                                                              │
│ Train-Test Split (80-20, stratified)                         │
│       ↓                                                      │
│ One-Hot Encoding (y: [0] → [1,0], [1] → [0,1])             │
│       ↓                                                      │
│ Model Training (2_train_model.py)                           │
│ ├─ Epochs: 50 (early stopping at ~30-40)                   │
│ ├─ Batch size: 32                                           │
│ ├─ Optimizer: Adam                                          │
│ ├─ Loss: Categorical Crossentropy                          │
│ └─ Callbacks: EarlyStopping, ReduceLROnPlateau,            │
│                ModelCheckpoint                             │
│       ↓                                                      │
│ Save model: speech_defect_model.h5 (12.48 MB)              │
│                                                              │
└──────────────────────────────────────────────────────────────┘
                               ↓
┌──────────────────────────────────────────────────────────────┐
│                   EVALUATION PIPELINE                       │
├──────────────────────────────────────────────────────────────┤
│                                                              │
│ Test Model (3_evaluate_model.py)                            │
│       ↓                                                      │
│ Generate Metrics:                                            │
│ ├─ Accuracy, Precision, Recall, F1-Score                   │
│ ├─ Confusion Matrix                                         │
│ ├─ ROC-AUC Curve                                            │
│ └─ Classification Report                                    │
│       ↓                                                      │
│ Visualizations:                                              │
│ ├─ training_history.png (loss & accuracy curves)            │
│ ├─ confusion_matrix.png                                     │
│ └─ roc_curve.png                                            │
│                                                              │
└──────────────────────────────────────────────────────────────┘
                               ↓
┌──────────────────────────────────────────────────────────────┐
│                   DEPLOYMENT (app.py)                       │
├──────────────────────────────────────────────────────────────┤
│                                                              │
│ User uploads/records audio (WAV)                             │
│       ↓                                                      │
│ Extract Mel-Spectrogram (same as training)                  │
│       ↓                                                      │
│ Predict: model.predict()                                     │
│       ↓                                                      │
│ Output: [healthy%, dysarthric%]                              │
│       ↓                                                      │
│ Display: Prediction + Confidence + Visualization            │
│                                                              │
└──────────────────────────────────────────────────────────────┘
```

---

## 11. COMMON MISTAKES TO AVOID DURING EVALUATION

❌ **Don't say:** "ReLU is used in output layer"
✅ **Say:** "ReLU is used in hidden layers. Softmax is used in output layer."

❌ **Don't say:** "Accuracy is the only metric"
✅ **Say:** "Accuracy alone can be misleading. Use precision, recall, F1-score, and ROC-AUC for comprehensive evaluation."

❌ **Don't say:** "Dropout increases model performance"
✅ **Say:** "Dropout reduces overfitting, improving generalization to unseen data."

❌ **Don't say:** "BatchNorm just normalizes data"
✅ **Say:** "BatchNorm normalizes layer inputs, acts as regularization, speeds training, and reduces internal covariate shift."

❌ **Don't say:** "Adam is better than SGD"
✅ **Say:** "Adam adapts learning rates per parameter, often converges faster, but SGD with momentum can generalize better. Choice depends on problem."

❌ **Don't say:** "Mel-spectrogram is just frequency spectrum"
✅ **Say:** "Mel-spectrogram applies mel-scale (matching human hearing) and log-scale (matching human perception) to the frequency spectrum."

---

**Good luck with your evaluation! You've got a solid project.** 🚀
