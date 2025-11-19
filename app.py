"""
Speech Defect Detection - Streamlit Web App (updated)
- Analyzer moved below upload area (no side analyzer)
- Light default theme + colorful design
- Creative header, cards, badges, and confidence bar
"""

import streamlit as st
import numpy as np
import matplotlib
# set non-interactive backend before other libs that may import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend for Streamlit
import matplotlib.axes
import matplotlib.pyplot as plt
import librosa
import librosa.display
import tensorflow as tf
import pickle
import tempfile
import os


# Cache model and labels
@st.cache_resource
def load_model_and_labels():
    model = tf.keras.models.load_model('models/speech_defect_model.h5')
    with open('models/labels.pkl', 'rb') as f:
        labels = pickle.load(f)
    return model, labels


def extract_mel_spectrogram(audio_path, sr=16000, n_mels=64, max_length=100):
    audio, _ = librosa.load(audio_path, sr=sr, duration=5)
    mel_spec = librosa.feature.melspectrogram(
        y=audio, sr=sr, n_mels=n_mels,
        n_fft=1024, hop_length=160
    )
    mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
    # normalize to [0,1]
    mel_spec_db = (mel_spec_db - mel_spec_db.min()) / (mel_spec_db.max() - mel_spec_db.min() + 1e-9)
    # pad or trim to fixed width
    if mel_spec_db.shape[1] < max_length:
        mel_spec_db = np.pad(mel_spec_db, pad_width=((0, 0), (0, max_length - mel_spec_db.shape[1])), mode='constant')
    else:
        mel_spec_db = mel_spec_db[:, :max_length]
    return mel_spec_db


# Page config
st.set_page_config(
    page_title="Speech Defect Detection",
    page_icon="🎤",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# --- LIGHT THEME & STYLING (CSS) ---
st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(180deg, #f8fbff 0%, #ffffff 50%);
        color: #111827;
    }
    .header {
        background: linear-gradient(90deg,#7dd3fc,#a78bfa);
        padding: 18px;
        border-radius: 12px;
        color: white;
        box-shadow: 0 6px 18px rgba(120, 120, 170, 0.08);
    }
    .subtle {
        color: #374151;
    }
    .card {
        background: linear-gradient(180deg, #ffffff, #fbfdff);
        padding: 14px;
        border-radius: 10px;
        box-shadow: 0 6px 18px rgba(99,102,241,0.06);
        border: 1px solid rgba(99,102,241,0.06);
    }
    div.stFileUploader > div {
        border-radius: 10px;
        border: 1px dashed rgba(15,23,42,0.06);
        padding: 10px;
        background: linear-gradient(180deg, rgba(255,255,255,0.6), rgba(255,255,255,0.9));
    }
    button[kind="primary"] {
        background: linear-gradient(90deg,#7c3aed,#06b6d4) !important;
        color: white !important;
        border-radius: 10px;
        padding: 8px 14px;
    }
    .file-details { font-size: 0.95rem; color:#374151; }
    </style>
    """,
    unsafe_allow_html=True
)


# --- Header ---
st.markdown(
    """
    <div class="header">
        <h1 style="margin:0;">🎤 Speech Defect Detection System</h1>
        <div style="margin-top:6px; font-size:14px; opacity:0.95">
            Detect speech disorders using a CNN on Mel spectrograms — upload a short WAV clip to analyze.
        </div>
    </div>
    """,
    unsafe_allow_html=True
)

st.write("")  # spacer


# Sidebar
with st.sidebar:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("📋 About This App")
    st.markdown(
        """
        **Model**: CNN on Mel Spectrograms  
        **Task**: Binary Classification — Healthy / Dysarthria  
        **Input**: WAV audio file (3–8 seconds)  
        **Output**: Predicted label + confidence
        """)
    st.markdown("</div>", unsafe_allow_html=True)
    st.write("")
    st.caption("Built with Streamlit & TensorFlow")


# Main content
container = st.container()

with container:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("📁 Upload Audio File")
    uploaded_file = st.file_uploader(
        "Choose a .wav audio file (3–8 sec recommended)",
        type=['wav'],
        help="Short recordings give best results"
    )

    if uploaded_file is not None:
        st.audio(uploaded_file, format='audio/wav')
        file_info = {
            "Filename": uploaded_file.name,
            "File Type": uploaded_file.type,
            "File Size (KB)": f"{uploaded_file.size / 1024:.2f}"
        }
        details_md = "<div class='file-details'><strong>File details:</strong><br>"
        for k, v in file_info.items():
            details_md += f"• <strong>{k}:</strong> {v}  <br>"
        details_md += "</div>"
        st.markdown(details_md, unsafe_allow_html=True)

        analyze_btn = st.button("🚀 Analyze Audio", type="primary")
    else:
        st.info("Upload a WAV file to enable analysis.")
        analyze_btn = False

    st.markdown("</div>", unsafe_allow_html=True)

    # Analysis area
    st.write("")
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("🔍 Analysis Results")

    # Load model
    model = None
    labels = None
    try:
        model, labels = load_model_and_labels()
    except Exception as e:
        st.error("❌ Error: Could not load model. Make sure `models/speech_defect_model.h5` and `models/labels.pkl` exist.")
        st.exception(e)

    if uploaded_file is None:
        st.info("No file uploaded yet.")
    elif model is None:
        st.error("Model unavailable — analysis disabled.")
    elif analyze_btn:
        try:
            with st.spinner("⏳ Processing audio..."):
                # Save uploaded file
                with tempfile.NamedTemporaryFile(delete=False, suffix='.wav') as tmp:
                    tmp.write(uploaded_file.getbuffer())
                    tmp_path = tmp.name

                # Extract features
                mel_spec = extract_mel_spectrogram(tmp_path)
                mel_spec_input = mel_spec.reshape(1, 64, 100, 1).astype(np.float32)

                # Predict
                prediction = model.predict(mel_spec_input, verbose=0)
                predicted_class_idx = int(np.argmax(prediction[0]))
                predicted_label = labels[predicted_class_idx]
                confidence = float(prediction[0][predicted_class_idx]) * 100.0

                # Display results
                st.success("✅ Analysis Complete!")
                st.markdown(f"### 🏷️ Predicted: **{predicted_label}**")
                st.markdown(f"#### Confidence: **{confidence:.2f}%**")
                st.progress(min(max(confidence / 100.0, 0.0), 1.0))

                # Class probabilities
                st.subheader("📊 Class Probabilities")
                prob_cols = st.columns(len(labels))
                for i, label in enumerate(labels):
                    with prob_cols[i]:
                        pct = prediction[0][i] * 100
                        st.metric(label, f"{pct:.2f}%")

                # Spectrogram - FIXED VERSION
                st.subheader("🎵 Mel Spectrogram")
                fig, ax = plt.subplots(figsize=(10, 4))
                
                # Store the image returned by specshow
                img = librosa.display.specshow(
                    mel_spec, 
                    x_axis='time', 
                    y_axis='mel', 
                    sr=16000, 
                    ax=ax
                )
                
                # Use fig.colorbar with the img object
                fig.colorbar(img, ax=ax, format='%+2.0f dB')
                
                # Display in Streamlit
                st.pyplot(fig)
                
                # Close figure to free memory
                plt.close(fig)

                st.markdown(f"**Model input shape:** `{mel_spec_input.shape}`")
                
                # Cleanup
                os.unlink(tmp_path)

        except Exception as e:
            st.error(f"❌ Error processing audio: {str(e)}")
            import traceback
            st.code(traceback.format_exc())
            
            # Cleanup
            try:
                if 'tmp_path' in locals() and os.path.exists(tmp_path):
                    os.unlink(tmp_path)
            except:
                pass

    st.markdown("</div>", unsafe_allow_html=True)


# Footer
st.write("")
st.markdown("---")
st.markdown(
    "<div style='display:flex; justify-content:space-between; align-items:center;'>"
    "<div>Built with ❤️ &nbsp; Streamlit • TensorFlow</div>"
    "<div style='opacity:0.8'>Speech Defect Detection Project</div>"
    "</div>",
    unsafe_allow_html=True
)
