## 🔍 Model Analysis Report: Why You're Getting 100% Dysarthric Predictions

### Executive Summary
Your model is **actually biased toward predicting HEALTHY**, but your voice is being classified as dysarthric. This means your audio features don't match what the model learned as "healthy" speech.

---

## 📊 Model Diagnostics

### Training Data Distribution
```
Healthy:     11,828 samples (65.7%) ✅ Majority class
Dysarthric:   6,177 samples (34.3%)
Ratio:        1.92:1 (Healthy has 1.92x more samples)
```

### Model Performance on Training Data
```
Overall Training Accuracy: 99.73%

Healthy predictions:     99.80% accuracy (11,828 samples)
  - Avg confidence: 99.82%
  - Range: 50.22% - 100.00%

Dysarthric predictions:  99.61% accuracy (6,177 samples)
  - Avg confidence: 99.60%
  - Range: 50.20% - 100.00%
```

### Model Bias Analysis
```
Output Layer Bias:
  - Healthy bias:    +0.3245 ✅ (favors healthy)
  - Dysarthric bias: -0.3245 (disfavors dysarthric)
  - Difference: 0.6490 (model is biased toward HEALTHY)
```

---

## ⚠️ Why Your Clear Voice Gets 100% Dysarthric

### Root Causes (in order of likelihood):

1. **Audio Quality Issues** (Most Likely)
   - Microphone compression or low bitrate
   - Background noise patterns
   - Audio codec limitations (MP3/compressed formats)
   - Solution: Use high-quality WAV files, test with clear audio

2. **Dataset Domain Mismatch**
   - The "healthy" samples in training have specific characteristics
   - Your voice might have different:
     - Pitch/tone
     - Speaking rate
     - Accent/dialect
     - Microphone characteristics
   - Solution: Collect more diverse healthy samples

3. **Feature Space Overlap**
   - Mel-spectrogram features from your voice are closer to dysarthric patterns in training data
   - The model learned specific patterns that your voice doesn't match
   - Solution: Adjust mel-spectrogram parameters or use additional features

4. **Insufficient Healthy Training Data**
   - Only ~12K healthy samples vs 6K dysarthric
   - Model may have learned incomplete representations of "healthy"
   - Solution: Collect more healthy voice samples, use data augmentation

---

## 🛠️ How to Fix This

### Quick Fixes (Try These First)

1. **Adjust Prediction Threshold**
   - Instead of 50% threshold, use 60% or 70%
   - Example: "If healthy_confidence > 0.6, predict healthy"

2. **Improve Audio Quality**
   - Ensure WAV is 16kHz, mono, high quality
   - Test with known healthy speakers
   - Reduce background noise
   - Speak clearly into the microphone at proper distance

3. **Use Different Test Samples**
   - Record from multiple speakers
   - Test with the original training data speakers
   - Compare results to establish baseline

### Medium-Term Fixes (Recommended)

4. **Retrain with Class Weights**
   - Modify `2_train_model.py` to use `class_weight`
   - Code:
   ```python
   class_weights = {
       0: 1.0,      # healthy weight
       1: 1.92      # dysarthric weight (higher to compensate for fewer samples)
   }
   
   history = model.fit(
       X_train, y_train,
       class_weight=class_weights,  # Add this
       validation_data=(X_val, y_val),
       epochs=50,
       batch_size=32
   )
   ```

5. **Use Data Augmentation**
   - Add techniques like:
     - Time stretching
     - Pitch shifting
     - Dynamic range compression
     - White noise addition
   - Libraries: `librosa`, `augly`, `audiomentations`

6. **Collect More Healthy Samples**
   - Current ratio: 65.7% healthy, 34.3% dysarthric
   - Target: 50-50 balance or at least adjust class weights

### Advanced Fixes (Long-term)

7. **Feature Engineering**
   - Add additional features beyond mel-spectrograms:
     - MFCC (Mel-Frequency Cepstral Coefficients)
     - Chromagram
     - Zero-crossing rate
     - Energy features
   - Stack features and retrain

8. **Ensemble Methods**
   - Train multiple models with different initializations
   - Combine predictions (voting, averaging)
   - Use uncertainty estimation

9. **Transfer Learning**
   - Use pre-trained models from larger speech datasets
   - Fine-tune on your dysarthria data

---

## 🧪 Testing Recommendations

### Test Your Setup:

1. **Record test samples from known healthy speakers**
   - Get 5-10 recordings from people with no speech issues
   - Test model predictions
   - If model still predicts dysarthric → issue is model/data bias

2. **Test with the original training speakers**
   - If available, test with recordings from training data
   - Model should predict correctly if no issue with your audio

3. **Check mel-spectrogram consistency**
   - Compare mel-spectrograms of your audio vs training data
   - Look for visual differences in frequency/time patterns

---

## 📝 Model Architecture Details

```
Total Parameters: 3,272,706 (12.48 MB)

Architecture:
├─ Conv2D (32 filters) → MaxPooling → Dropout(0.25)
├─ Conv2D (64 filters) → MaxPooling → Dropout(0.25)
├─ Conv2D (128 filters) → MaxPooling → Dropout(0.25)
├─ Flatten
├─ Dense (256) → Dropout(0.5)
├─ Dense (128) → Dropout(0.5)
└─ Dense (2 - output) → Softmax

Input: (64 mel-bins, 100 time-steps, 1 channel)
Output: [healthy_probability, dysarthric_probability]
```

---

## ✅ Action Items

- [ ] Test with high-quality WAV files (16kHz, mono, clear audio)
- [ ] Try different speakers to verify model behavior
- [ ] Implement class weights in training if bias confirmed
- [ ] Collect more healthy speech samples
- [ ] Consider threshold adjustment (0.6 instead of 0.5)
- [ ] Add mel-spectrogram visualization debugging to app
- [ ] Experiment with feature engineering

---

## 📞 Quick Debugging Checklist

When you upload audio and get 100% dysarthric:

1. ✅ Check the mel-spectrogram visualization
   - Compare with known healthy samples
   - Look for visible differences

2. ✅ Expand "Debug Information" section in app
   - See raw model probabilities
   - Verify it's really 100% dysarthric

3. ✅ Record from different sources
   - Different microphone
   - Different environment
   - Different speaker

4. ✅ Verify WAV file quality
   - Check sample rate (should be 16000 Hz)
   - Check if mono or stereo
   - Check bitrate and encoding

---

**Generated:** 2025-11-24
**Model:** speech_defect_model.h5
**Training Accuracy:** 99.73%
