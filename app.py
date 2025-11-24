"""
Speech Defect Detection - Streamlit Web App (Final - UI only changes)
- Keeps original model & feature logic unchanged
- Removed the top-right "Model (CNN)" metric
- Moved About & Tips section to the bottom of the page (visible on both tabs)
- Increased font sizes for headings, cards and texts and added colorful theme
- Made layout use the entire page (wide) and reduced excessive white space with relaxed background
- No logic changes to loading, feature extraction, or prediction pipeline

Expect: models/speech_defect_model.h5 and models/labels.pkl in ./models/
"""

import streamlit as st
import numpy as np
import matplotlib
# Use non-interactive backend for Streamlit before importing pyplot
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import librosa
import librosa.display
import tensorflow as tf
import pickle
import tempfile
import os
from datetime import datetime

# Try to import the recorder component
try:
    from audio_recorder_streamlit import audio_recorder
    RECORDER_AVAILABLE = True
except Exception:
    RECORDER_AVAILABLE = False

# --------------------
# Helper functions (logic preserved)
# --------------------
@st.cache_resource
def load_model_and_labels():
    model = tf.keras.models.load_model('models/speech_defect_model.h5')
    with open('models/labels.pkl', 'rb') as f:
        labels = pickle.load(f)
    return model, labels


def extract_mel_spectrogram(audio_path, sr=16000, n_mels=64, max_length=100):
    # Keep behavior: load up to 5s, mel spectrogram with given n_fft/hop_length
    audio, _ = librosa.load(audio_path, sr=sr, duration=5)
    
    # Ensure audio is not empty or too short
    if len(audio) < sr:  # Less than 1 second
        st.warning("⚠️  Audio is very short (<1s). Results may be less reliable.")
    
    mel_spec = librosa.feature.melspectrogram(
        y=audio, sr=sr, n_mels=n_mels,
        n_fft=1024, hop_length=160
    )
    
    # Convert to log scale (dB)
    mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
    
    # Normalize to [0,1] range - SAME AS TRAINING
    min_val = mel_spec_db.min()
    max_val = mel_spec_db.max()
    
    # Prevent division by zero or invalid values
    if max_val == min_val:
        mel_spec_db = np.zeros_like(mel_spec_db)
    else:
        mel_spec_db = (mel_spec_db - min_val) / (max_val - min_val + 1e-9)
    
    # Ensure values are in valid range [0, 1]
    mel_spec_db = np.clip(mel_spec_db, 0, 1)
    
    # Pad or trim to fixed width
    if mel_spec_db.shape[1] < max_length:
        mel_spec_db = np.pad(mel_spec_db, pad_width=((0, 0), (0, max_length - mel_spec_db.shape[1])), mode='constant', constant_values=0)
    else:
        mel_spec_db = mel_spec_db[:, :max_length]
    
    return mel_spec_db


def predict_from_path(model, labels, path):
    mel_spec = extract_mel_spectrogram(path)
    mel_spec_input = mel_spec.reshape(1, 64, 100, 1).astype(np.float32)
    prediction = model.predict(mel_spec_input, verbose=0)
    predicted_class_idx = int(np.argmax(prediction[0]))
    predicted_label = labels[predicted_class_idx]
    confidence = float(prediction[0][predicted_class_idx]) * 100.0
    return {
        'mel_spec': mel_spec,
        'pred': prediction[0],
        'label': predicted_label,
        'confidence': confidence,
        'input_shape': mel_spec_input.shape
    }


# --------------------
# Page config + Styling
# --------------------
st.set_page_config(page_title="Speech Defect Detection", page_icon="🎤", layout="wide")

st.markdown(
    """
    <style>
    :root{ --accent1:#7c3aed; --accent2:#06b6d4; --card:#ffffff; --heading:#0f172a }
    /* relaxed, slightly colorful background */
    .stApp { background: linear-gradient(180deg,#f0f9ff 0%, #fef6ff 40%, #fff7ed 100%); color:var(--heading); }

    /* Topbar and brand */
    .topbar{ display:flex; align-items:center; gap:20px; }
    .brand { padding:14px 18px; border-radius:14px; background:linear-gradient(90deg,var(--accent1),var(--accent2)); color:white; font-weight:800; font-size:1.6rem }

    /* Bigger headings and card text */
    h1 { font-size:2.4rem !important; color:var(--accent1); }
    h2 { font-size:1.6rem !important; color:var(--accent2); }
    .muted{ color:#475569; font-size:1.05rem }

    .card { background: rgba(255,255,255,0.95); padding:22px; border-radius:16px; box-shadow: 0 18px 40px rgba(12,18,60,0.06); border: 1px solid rgba(2,6,23,0.04); }
    .small { font-size:1.05rem }
    .file-uploader{ border-radius:12px }
    .prog-wrap{ background: linear-gradient(90deg,#fee2e2,#ecfccb); border-radius:12px; padding:8px }
    .badge { background:linear-gradient(90deg,#eef2ff,#f0f9ff); color:#0f172a; padding:8px 12px; border-radius:999px; font-weight:700; display:inline-block; margin-bottom:8px; }

    /* expand main elements to use page width */
    .stContainer { max-width: 1400px; padding-left:28px; padding-right:28px }

    /* enlarge buttons and inputs */
    .stButton>button { padding:10px 18px; font-size:1.05rem }
    .stFileUploader>div { font-size:1.02rem }

    /* make spectrogram area larger */
    .spectro { width:100%; }

    /* reduce blank areas */
    .css-1d391kg { gap: 18px; } /* layout spacing tweaks (class can change between Streamlit versions) */
    </style>
    """,
    unsafe_allow_html=True
)

# Header
st.markdown(
    """
    <div style="display: flex; flex-direction: column; margin-bottom: 20px;">
        <div class="brand" style="width: 100%; margin-bottom: 15px; padding: 20px; border-radius: 10px;">
            🎤 Speech Defect Detection
        </div>
        <div>
            <p style="margin: 0 0 8px 0; font-size: 1.25rem; font-weight: 700; color: var(--accent2);">
                Lightweight CNN on Mel Spectrograms
            </p>
            <p style="margin: 0; font-size: 1.05rem; color: #475569;">
                Upload or record a short WAV clip (3–8s) to analyze.
            </p>
        </div>
    </div>
    """,
    unsafe_allow_html=True
)

st.write("")

# Main layout: use large left area for controls and full-width results below
left, right = st.columns([3,1])

    # Tabs: Upload / Record
tab1, tab2 = st.tabs(["📁 Upload", "🎙️ Record"])

with tab1:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<h2>Upload an audio file</h2>', unsafe_allow_html=True)
    uploaded_file = st.file_uploader("Choose a .wav audio file (3–8 sec recommended)", type=['wav'])
    if uploaded_file is not None:
        st.audio(uploaded_file, format='audio/wav')
        st.markdown(f"**Filename:** {uploaded_file.name}  \n**Size:** {uploaded_file.size/1024:.1f} KB")
        analyze_upload_btn = st.button('🚀 Analyze Audio (Upload)')
    else:
        analyze_upload_btn = False
    st.markdown('</div>', unsafe_allow_html=True)

with tab2:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<h2>Record from your microphone</h2>', unsafe_allow_html=True)

    if RECORDER_AVAILABLE:
        st.caption("Click to start/stop recording (browser microphone access required)")
        # audio_recorder returns WAV bytes when recording is stopped, or None
        recorded_audio = audio_recorder(
            text="🎙️ Click to Record",
            recording_color="#ff4b4b",
            neutral_color="#6c757d",
            icon_size="3x",
        )
        if recorded_audio is not None:
            st.audio(recorded_audio, format="audio/wav")
            st.markdown(f"**Recorded size:** {len(recorded_audio)/1024:.1f} KB")
            analyze_record_btn = st.button('🚀 Analyze Recording (Record)')
        else:
            analyze_record_btn = False
    else:
        st.info('Microphone recorder component not installed. To enable recording, run:')
        st.code('pip install audio-recorder-streamlit')
        st.markdown('Then restart the app. Fallback: record audio externally and upload in the Upload tab.')
        recorded_audio = None
        analyze_record_btn = False

    st.markdown('</div>', unsafe_allow_html=True)


# --------------------
# Load model & labels
# --------------------
model = None
labels = None
try:
    model, labels = load_model_and_labels()
except Exception as e:
    st.error("❌ Error: Could not load model. Make sure `models/speech_defect_model.h5` and `models/labels.pkl` exist.")
    st.exception(e)

# --------------------
# Analysis pipeline (shared)
# --------------------
def run_analysis_from_file(path):
    try:
        results = predict_from_path(model, labels, path)
        # Present results
        st.success('✅ Analysis Complete!')
        
        # DEBUG: Show raw predictions
        with st.expander("🔍 Debug Information (Click to expand)"):
            st.markdown("**Raw Model Predictions:**")
            for i, label in enumerate(labels):
                prob = results['pred'][i] * 100
                st.write(f"- {label}: {prob:.2f}%")
            st.markdown(f"**Input Shape:** {results['input_shape']}")
            st.markdown(f"**Audio File:** {os.path.basename(path)}")
        
        st.markdown(f"<h2 style='color:var(--accent1)'>🏷️ Predicted: <strong>{results['label']}</strong></h2>", unsafe_allow_html=True)

        # Confidence bar + metric
        confidence = results['confidence']
        st.markdown('<div style="font-weight:700; margin-top:8px">Confidence</div>', unsafe_allow_html=True)
        prog_col1, prog_col2 = st.columns([8,2])
        with prog_col1:
            st.progress(min(max(confidence / 100.0, 0.0), 1.0))
        with prog_col2:
            st.metric('Confidence', f"{confidence:.2f}%")

        st.markdown('---')
        # Class probabilities with badges
        st.subheader('Class Probabilities')
        prob_cols = st.columns(len(labels))
        for i, label in enumerate(labels):
            with prob_cols[i]:
                pct = results['pred'][i] * 100
                st.markdown(f"<div class='badge'>{label}: {pct:.2f}%</div>", unsafe_allow_html=True)

        st.markdown('---')
        # Spectrogram
        st.subheader('Mel Spectrogram')
        fig, ax = plt.subplots(figsize=(14, 4))
        img = librosa.display.specshow(results['mel_spec'], x_axis='time', y_axis='mel', sr=16000, ax=ax)
        fig.colorbar(img, ax=ax, format='%+2.0f dB')
        ax.set_title('Mel Spectrogram (normalized)')
        st.pyplot(fig)
        plt.close(fig)

        st.markdown(f"**Model input shape:** `{results['input_shape']}`")
    except Exception as e:
        st.error(f"❌ Error processing audio: {str(e)}")
        import traceback
        st.code(traceback.format_exc())


# Trigger analysis for Upload tab
if 'analyze_upload_btn' in locals() and analyze_upload_btn and uploaded_file is not None and model is not None:
    with st.spinner('⏳ Processing uploaded audio...'):
        with tempfile.NamedTemporaryFile(delete=False, suffix='.wav') as tmp:
            tmp.write(uploaded_file.getbuffer())
            tmp_path = tmp.name
        try:
            run_analysis_from_file(tmp_path)
        finally:
            try:
                os.unlink(tmp_path)
            except:
                pass

# Trigger analysis for Record tab
if RECORDER_AVAILABLE and recorded_audio is not None and 'analyze_record_btn' in locals() and analyze_record_btn and model is not None:
    with st.spinner('⏳ Processing recorded audio...'):
        with tempfile.NamedTemporaryFile(delete=False, suffix='.wav') as tmp:
            tmp.write(recorded_audio)
            tmp_path = tmp.name
        try:
            run_analysis_from_file(tmp_path)
        finally:
            try:
                os.unlink(tmp_path)
            except:
                pass

# --------------------
# ABOUT & TIPS (moved to bottom and visible on both tabs)
# --------------------
st.markdown('---')
st.markdown('<div class="card">', unsafe_allow_html=True)
st.markdown('<h2 style="color:var(--accent2)">About</h2>', unsafe_allow_html=True)
st.markdown(
    """
    - **Task:** Binary classification — Healthy / Dysarthria  
    - **Input:** WAV (3–8s recommended)  
    - **Output:** Predicted label + confidence
    """
)
st.markdown('---')
st.markdown('<h2 style="color:var(--accent1)">Tips</h2>', unsafe_allow_html=True)
st.markdown(
    """
    • Use a quiet environment  
    • Speak clearly and keep the mic ~20–30 cm from mouth  
    • If using Record tab, click Stop then Analyze Recording.
    """
)
st.markdown('</div>', unsafe_allow_html=True)

# Footer
st.markdown('---')
colf1, colf2 = st.columns([3,1])
with colf1:
    st.markdown('<div style="font-size:1rem">Built with ❤️ · Streamlit · TensorFlow</div>', unsafe_allow_html=True)
with colf2:
    st.markdown(f"<div class='small muted'>Updated: {datetime.utcnow().strftime('%Y-%m-%d')}</div>", unsafe_allow_html=True)
