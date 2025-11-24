## VISUAL REFERENCE - All Technical Concepts at a Glance

---

## ACTIVATION FUNCTION COMPARISON

### ReLU vs Softmax

```
ReLU FUNCTION                    SOFTMAX FUNCTION
─────────────────────────────────────────────────────

f(x) = max(0, x)                 σ(z)ᵢ = e^zᵢ / Σe^zⁱ

     y                                 y
     │      /                          │    ─────
     │     /                           │   /
     │    /                            │  /
  ───┼───/─────────── x             ──┼─────────── x
    0│  /                           -∞ │ 0
     │ /                              │

Input: [1, 2, 3]              Input: [1, 2, 3]
Output: [1, 2, 3]             Output: [0.09, 0.24, 0.67]
         (all positive)        (sum = 1.0 = 100%)

Used in: Hidden layers         Used in: Output layer only

Why: Non-linearity            Why: Probabilities
```

---

## CNN LAYER VISUALIZATION

### What Each Layer Does

```
INPUT MEL-SPECTROGRAM (64×100)
    ▼
    ┌─────────────────────────────────┐
    │ Conv2D(32, 3×3, ReLU)           │ ← Detect 32 patterns
    │ Learns: edges, lines, curves    │
    │ Output: 64×100×32               │
    └─────────────────────────────────┘
    ▼
    ┌─────────────────────────────────┐
    │ MaxPooling(2×2)                 │ ← Keep strong patterns
    │ 4 pixels → 1 pixel              │
    │ Output: 32×50×32                │ ← 50% smaller
    └─────────────────────────────────┘
    ▼
    ┌─────────────────────────────────┐
    │ Dropout(0.25)                   │ ← Drop 25% randomly
    │ Prevents overfitting            │
    │ Output: 32×50×32                │
    └─────────────────────────────────┘
    
    [REPEAT 2 MORE TIMES with 64, 128 filters]
    
    ▼
    ┌─────────────────────────────────┐
    │ Flatten                         │ ← Convert to 1D
    │ 8 × 12 × 128 → 12,288           │
    └─────────────────────────────────┘
    ▼
    ┌─────────────────────────────────┐
    │ Dense(256, ReLU) + Dropout(0.5) │ ← Learn patterns
    │ 12,288 → 256                    │
    └─────────────────────────────────┘
    ▼
    ┌─────────────────────────────────┐
    │ Dense(128, ReLU) + Dropout(0.5) │ ← Compress features
    │ 256 → 128                       │
    └─────────────────────────────────┘
    ▼
    ┌─────────────────────────────────┐
    │ Dense(2, Softmax)               │ ← Output probabilities
    │ 128 → 2                         │
    │ [Healthy%, Dysarthric%]         │
    └─────────────────────────────────┘
```

---

## DROPOUT VISUALIZATION

### How Dropout Works

```
TRAINING TIME (with dropout)      TESTING TIME (no dropout)

Input neurons:                    Input neurons:
[1.2, 0.8, 2.1, 1.5]            [1.2, 0.8, 2.1, 1.5]
  ▼                               ▼
Random drop (25%):               All active:
[1.2,  X, 2.1,  X]              [1.2, 0.8, 2.1, 1.5]
  ▼                               ▼
Scale remaining:                 Direct use:
[1.6, 2.8]                       [1.2, 0.8, 2.1, 1.5]
  
Effect: Ensemble of models      Effect: Full model
```

---

## BATCH NORMALIZATION

### Before & After BatchNorm

```
BEFORE BATCHNORM          AFTER BATCHNORM
────────────────────────────────────────

Data:                     Data:
[0.1, 500, 0.05]         [-1.2, 1.1, -0.9]
[10000, 0.2, 50]         [1.0, -1.3, 0.8]

Mean: 2017               Mean: 0
Variance: large          Variance: 1 (normalized)

Training: Slow            Training: Fast
Unstable: Yes            Stable: Yes
```

---

## MEL-SPECTROGRAM TRANSFORMATION

```
AUDIO WAV FILE
    ▼
┌─────────────────────────┐
│ Load: 16000 Hz, mono    │
│ Signal: amplitude×time  │
│ [1.2, -0.8, 0.4, ...]   │
└─────────────────────────┘
    ▼
┌─────────────────────────┐
│ STFT                    │
│ Time → Frequency        │
│ Complex values          │
│ 1024 window, 160 hop    │
└─────────────────────────┘
    ▼
┌─────────────────────────┐
│ Power Spectrogram       │
│ |STFT|²                 │
│ Non-negative values     │
└─────────────────────────┘
    ▼
┌─────────────────────────┐
│ Mel-Scale Conversion    │
│ Human-like scale        │
│ 64 frequency bins       │
└─────────────────────────┘
    ▼
┌─────────────────────────┐
│ Log-Scale (dB)          │
│ 20 × log₁₀(power)       │
│ Human-like loudness     │
└─────────────────────────┘
    ▼
┌─────────────────────────┐
│ Normalize [0, 1]        │
│ (x - min) / (max - min) │
│ Consistent input        │
└─────────────────────────┘
    ▼
MEL-SPECTROGRAM (64×100×1)
```

---

## TRAINING LOOP FLOWCHART

```
START
  │
  ▼
┌──────────────────────────────────┐
│ For each epoch (1-50):           │
└──────────────────────────────────┘
  │
  ▼
  ┌──────────────────────────────────┐
  │ For each batch (32 samples):     │
  └──────────────────────────────────┘
    │
    ▼
    ┌───────────────────────────────────┐
    │ 1. FORWARD PASS                   │
    │    Input → Model → Output         │
    │    [64,100,1] → [0.9, 0.1]       │
    └───────────────────────────────────┘
      │
      ▼
    ┌───────────────────────────────────┐
    │ 2. CALCULATE LOSS                 │
    │    Categorical Crossentropy       │
    │    Loss = 0.05 (small = good)     │
    └───────────────────────────────────┘
      │
      ▼
    ┌───────────────────────────────────┐
    │ 3. BACKWARD PASS                  │
    │    Calculate gradients ∂L/∂w      │
    │    How much to change each weight?│
    └───────────────────────────────────┘
      │
      ▼
    ┌───────────────────────────────────┐
    │ 4. UPDATE WEIGHTS                 │
    │    w = w - lr × gradient          │
    │    Move in direction of loss      │
    └───────────────────────────────────┘
      │
      └─→ [Next batch]
  
  [End of epoch]
    │
    ▼
  ┌──────────────────────────────────┐
  │ Check Early Stopping?            │
  │ Val loss improved? No → Stop     │
  │ Val loss improved? Yes → Continue│
  └──────────────────────────────────┘
    │
    └─→ [Next epoch]

END (99.73% accuracy achieved)
```

---

## SOFTMAX PROBABILITY CALCULATION

### Real Example

```
Input from Dense(128):        w = [0.1, 0.2, ..., -0.5]
                              b = [-0.1, 0.1]

Logits (before softmax):
z₀ = w₀·x + b₀ = 2.5 (healthy)
z₁ = w₁·x + b₁ = -1.2 (dysarthric)

Softmax calculation:
e^z₀ = e^2.5 = 12.18
e^z₁ = e^-1.2 = 0.30
Sum = 12.48

Softmax output:
σ₀ = 12.18 / 12.48 = 0.976 = 97.6% healthy
σ₁ = 0.30 / 12.48 = 0.024 = 2.4% dysarthric

Prediction: HEALTHY (highest probability)
Confidence: 97.6%

Check: 97.6% + 2.4% = 100% ✓
```

---

## CONFUSION MATRIX

```
┌─────────────────────────────────────────────┐
│           PREDICTED                         │
│      Healthy    Dysarthric                  │
├─────────────────────────────────────────────┤
│Healthy  TP        FN      (True samples:  │
│         Correct   Wrong   healthy)         │
│                                             │
│Dysarthric FP      TN      (True samples:  │
│         Wrong    Correct  dysarthric)      │
└─────────────────────────────────────────────┘

TP = True Positive (correctly predicted healthy)
FN = False Negative (missed dysarthric, predicted healthy)
FP = False Positive (incorrectly predicted healthy)
TN = True Negative (correctly predicted dysarthric)

Your model: Expected ~99.5% on diagonal (TP + TN)
```

---

## EVALUATION METRICS SUMMARY

```
HIGH PRECISION        HIGH RECALL
(Few false alarms)    (Few missed cases)

✓ 95% healthy pred    ✓ 98% dysarthric
  are actually         cases found
  healthy

✗ 5% wrong            ✗ 2% dysarthric
                      cases missed

Use: When false      Use: When missing
positives costly     cases is costly

Your model has HIGH in both (99%+)
```

---

## OVERFITTING vs GENERALIZATION

```
OVERFITTING                GENERALIZATION
(No dropout)               (With dropout)

Training:   99%            Training:  99%
Testing:    60%            Testing:   98%

        ╱╲                         ╱╲
       ╱  ╲                       ╱  ╲
      ╱    ╲                     ╱    ╲
     ╱      ╲                   ╱      ╲
    ╱        ╲────────────     ╱────────╲
   ╱                      │   ╱          │
  ╱─Training              │  ╱─Training  │
                          │              │
  ───Test (drops!)        │  ───Test(stable)

Problem: Memorized      Benefit: Works on
training data only      unseen data

Solution: Use dropout, early stopping, regularization
Your model: Uses all three ✓
```

---

## KEY COMPARISON TABLE

| Aspect | ReLU | Softmax | Conv2D | Dense | Dropout | BatchNorm |
|--------|------|---------|---------|-------|---------|-----------|
| **Location** | Hidden | Output | Early | Late | All | After Conv |
| **Purpose** | Nonlinearity | Probability | Extract | Classify | Regularize | Normalize |
| **Output range** | [0, ∞) | [0, 1] | Image | Vector | Same | Normalized |
| **Formula** | max(0,x) | e^z/Σe^z | 3×3 filter | w·x+b | Drop neurons | (x-μ)/σ |
| **Use cases** | Most layers | Final only | Detect patterns | Combine | Prevent overfit | Speed training |

---

**Print these pages or screenshot them for quick reference during evaluation!** 📸
