# 1_prepare_data.py - UPDATED FOR TORGO FOLDER STRUCTURE
# Adapted for F_Con, F_Dys, M_Con, M_Dys folders

"""
Speech Defect Detection - Data Preparation
Converts audio files to Mel spectrograms
Works with TORGO dataset structure: F_Con, F_Dys, M_Con, M_Dys
"""

import os
import numpy as np
import librosa
import pickle
from pathlib import Path
import matplotlib.pyplot as plt


class AudioProcessor:
    """Process audio files and extract Mel spectrograms"""
    
    def __init__(self, sr=16000, n_mels=64, max_length=100):
        """
        Args:
            sr: Sample rate (Hz)
            n_mels: Number of mel frequency bins
            max_length: Maximum time steps for spectrogram
        """
        self.sr = sr
        self.n_mels = n_mels
        self.max_length = max_length
    
    def extract_mel_spectrogram(self, audio_path):
        """
        Load audio file and convert to Mel spectrogram
        
        Args:
            audio_path: Path to .wav file
        
        Returns:
            mel_spec_db: 2D numpy array (n_mels, max_length)
        """
        try:
            # Load audio file
            audio, sr = librosa.load(audio_path, sr=self.sr, duration=5)
            
            # Compute Mel spectrogram
            mel_spec = librosa.feature.melspectrogram(
                y=audio,
                sr=sr,
                n_mels=self.n_mels,
                n_fft=1024,
                hop_length=160
            )
            
            # Convert to log scale (dB)
            mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
            
            # Normalize to 0-1 range
            mel_spec_db = (mel_spec_db - mel_spec_db.min()) / (mel_spec_db.max() - mel_spec_db.min() + 1e-9)
            
            # Pad or truncate to fixed length
            if mel_spec_db.shape[1] < self.max_length:
                pad_width = self.max_length - mel_spec_db.shape[1]
                mel_spec_db = np.pad(mel_spec_db, pad_width=((0, 0), (0, pad_width)), mode='constant')
            else:
                mel_spec_db = mel_spec_db[:, :self.max_length]
            
            return mel_spec_db
        
        except Exception as e:
            print(f"  ⚠️  Error loading {os.path.basename(audio_path)}: {str(e)[:50]}")
            return None
    
    def load_dataset_torgo(self, data_dir="data"):
        """
        Load TORGO dataset with folder structure:
        - F_Con: Female control (healthy)
        - F_Dys: Female dysarthric
        - M_Con: Male control (healthy)
        - M_Dys: Male dysarthric
        
        Args:
            data_dir: Root directory containing TORGO folders
        
        Returns:
            X: Feature array (num_files, n_mels, max_length)
            y: Label array (num_files,)
            labels: List of label names ['healthy', 'dysarthric']
        """
        X = []
        y = []
        labels = ['healthy', 'dysarthric']
        
        # Define folder mappings
        folder_mappings = {
            'F_Con': 0,      # Female control → healthy
            'M_Con': 0,      # Male control → healthy
            'F_Dys': 1,      # Female dysarthric → dysarthric
            'M_Dys': 1       # Male dysarthric → dysarthric
        }
        
        # Process each folder type
        for folder_name, label in folder_mappings.items():
            folder_path = os.path.join(data_dir, folder_name)
            
            if not os.path.exists(folder_path):
                print(f"⚠️  WARNING: Folder not found: {folder_path}")
                continue
            
            # Get label name
            label_name = labels[label]
            print(f"\n📁 Processing {folder_name} ({label_name} speech)...")
            
            # Count .wav files in this folder (recursively)
            audio_files = []
            for root, dirs, files in os.walk(folder_path):
                for file in files:
                    if file.endswith('.wav'):
                        audio_files.append(os.path.join(root, file))
            
            print(f"   Found {len(audio_files)} audio files")
            
            # Process each audio file
            processed_count = 0
            failed_count = 0
            
            for idx, audio_path in enumerate(audio_files):
                mel_spec = self.extract_mel_spectrogram(audio_path)
                
                if mel_spec is not None:
                    X.append(mel_spec)
                    y.append(label)
                    processed_count += 1
                else:
                    failed_count += 1
                
                # Print progress every 10 files
                if (idx + 1) % 10 == 0:
                    print(f"   ✓ Processed {idx + 1}/{len(audio_files)}")
            
            print(f"   ✅ {processed_count} files processed, {failed_count} failed")
        
        # Check if any files were processed
        if len(X) == 0:
            print("\n❌ ERROR: No audio files were processed!")
            print("Please check:")
            print("  1. Data folder structure (F_Con, F_Dys, M_Con, M_Dys)")
            print("  2. .wav files exist in these folders")
            print("  3. File permissions are correct")
            return None, None, labels
        
        # Convert to numpy arrays
        X = np.array(X)
        y = np.array(y)
        
        # Add channel dimension for CNN (height, width, channels)
        X = X.reshape(X.shape[0], X.shape[1], X.shape[2], 1)
        
        return X, y, labels


def main():
    """Main function to prepare data"""
    
    print("=" * 70)
    print("SPEECH DEFECT DETECTION - DATA PREPARATION")
    print("TORGO Dataset with F_Con, F_Dys, M_Con, M_Dys folders")
    print("=" * 70)
    
    # Check if data directory exists
    if not os.path.exists('data'):
        print("\n❌ ERROR: 'data' folder not found!")
        print("\nExpected folder structure:")
        print("  data/")
        print("    ├── F_Con/     (Female control - healthy)")
        print("    ├── F_Dys/     (Female dysarthric)")
        print("    ├── M_Con/     (Male control - healthy)")
        print("    └── M_Dys/     (Male dysarthric)")
        return
    
    # Check for TORGO folders
    torgo_folders = ['F_Con', 'F_Dys', 'M_Con', 'M_Dys']
    found_folders = []
    missing_folders = []
    
    print("\n🔍 Checking for TORGO folders...")
    for folder in torgo_folders:
        folder_path = os.path.join('data', folder)
        if os.path.exists(folder_path):
            found_folders.append(folder)
            print(f"   ✅ Found: {folder}")
        else:
            missing_folders.append(folder)
            print(f"   ⚠️  Missing: {folder}")
    
    if len(found_folders) == 0:
        print("\n❌ ERROR: No TORGO folders found in 'data' directory!")
        print("Please extract the Kaggle TORGO dataset to the data folder")
        return
    
    if len(missing_folders) > 0:
        print(f"\n⚠️  Note: Some folders are missing: {missing_folders}")
        print("   This is okay - will process available folders")
    
    # Initialize processor
    processor = AudioProcessor(sr=16000, n_mels=64, max_length=100)
    
    # Load dataset
    print("\n🔄 Loading and processing audio files...")
    X, y, labels = processor.load_dataset_torgo('data')
    
    if X is None:
        print("\n❌ Failed to process dataset. Exiting.")
        return
    
    print("\n" + "=" * 70)
    print("DATASET SUMMARY")
    print("=" * 70)
    print(f"✓ Total samples: {X.shape[0]}")
    print(f"✓ Feature shape: {X.shape}")
    print(f"  - Samples: {X.shape[0]}")
    print(f"  - Mel bins: {X.shape[1]}")
    print(f"  - Time steps: {X.shape[2]}")
    print(f"  - Channels: {X.shape[3]}")
    
    print(f"\n✓ Label shape: {y.shape}")
    print(f"✓ Labels: {labels}")
    
    print(f"\n✓ Class distribution:")
    unique, counts = np.unique(y, return_counts=True)
    for label_idx, count in zip(unique, counts):
        percentage = (count / len(y)) * 100
        print(f"  - {labels[label_idx]}: {count} files ({percentage:.1f}%)")
    
    # Save processed data
    os.makedirs('models', exist_ok=True)
    
    print("\n💾 Saving processed data...")
    np.save('models/X.npy', X)
    np.save('models/y.npy', y)
    
    with open('models/labels.pkl', 'wb') as f:
        pickle.dump(labels, f)
    
    print("✓ Saved: models/X.npy (features)")
    print("✓ Saved: models/y.npy (labels)")
    print("✓ Saved: models/labels.pkl (label names)")
    
    # Visualize a sample
    print("\n📊 Visualizing sample spectrograms...")
    os.makedirs('output', exist_ok=True)
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Find one healthy and one dysarthric sample
    healthy_idx = np.where(y == 0)[0][0]
    dysarthric_idx = np.where(y == 1)[0][0]

    for idx, sample_idx in enumerate([healthy_idx, dysarthric_idx]):
        ax = axes[idx]
        img = librosa.display.specshow(
            X[sample_idx, :, :, 0],
            x_axis='time',
            y_axis='mel',
            sr=16000,
            ax=ax
        )
        ax.set_title(f'Sample: {labels[y[sample_idx]]}', fontweight='bold')

        # Pass the image explicitly to colorbar
        fig.colorbar(img, ax=ax, format='%+2.0f dB')
    
    plt.tight_layout()
    plt.savefig('output/sample_spectrograms.png', dpi=100, bbox_inches='tight')
    plt.close()
    print("✓ Saved: output/sample_spectrograms.png")
    
    print("\n" + "=" * 70)
    print("✅ DATA PREPARATION COMPLETE!")
    print("=" * 70)
    print("\nNext step: Run python 2_train_model.py")


if __name__ == '__main__':
    main()
