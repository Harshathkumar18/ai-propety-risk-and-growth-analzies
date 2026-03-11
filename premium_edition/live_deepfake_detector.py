import streamlit as st
from streamlit_webrtc import webrtc_streamer, WebRtcMode, AudioProcessorBase
import librosa
import numpy as np
import matplotlib.pyplot as plt
import queue
import time
import os

st.set_page_config(page_title="AI Voice Detector", page_icon="🎙️", layout="wide")

st.title("🎙️ Real-time AI Voice (Deepfake) Detector")
st.markdown("""
Welcome to the AI Voice Detector. This tool captures live audio from your microphone, extracts MFCC features using `librosa`, and analyzes the stream to detect synthetic (AI-generated) voice overlays in real-time.
""")

st.markdown("---")

# Configuration
CONFIDENCE_THRESHOLD = 0.80

def detect_deepfake(audio_data, sr):
    """
    Placeholder detect function.
    Extracts MFCC features via librosa and simulates a prediction from a pre-trained model
    such as a Scikit-learn SVM or a TensorFlow Deep Learning model.
    """
    try:
        # Librosa feature extraction expects float arrays, shape (n,)
        # Warning: in real-time we suppress librosa warnings for short windows if needed
        import warnings
        warnings.filterwarnings("ignore")
        
        mfccs = librosa.feature.mfcc(y=audio_data, sr=sr, n_mfcc=13)
        # Average the MFCCs across time to create a feature vector
        mfccs_mean = np.mean(mfccs.T, axis=0)
        
        # -----------------------------------------------------------------
        # PLACEHOLDER PREDICTION LOGIC
        # -----------------------------------------------------------------
        # Replace this with your actual model prediction, e.g.:
        # return model.predict_proba([mfccs_mean])[0][1]
        
        # Simulating prediction for demonstration purposes:
        # It usually stays baseline real, with occasional artificial spikes 
        # to trigger the Deepfake detection.
        np.random.seed(int(time.time()))
        base_prob = np.random.uniform(0.01, 0.35)
        
        # 15% chance to simulate a detected deepfake interval
        if np.random.random() > 0.85:
            base_prob = np.random.uniform(0.81, 0.99)
            
        return base_prob
    except Exception as e:
        return 0.0

# Queue to transport processing results from the WebRTC audio thread to the main Streamlit thread
result_queue = queue.Queue()

class AudioProcessor(AudioProcessorBase):
    def __init__(self):
        self.audio_buffer = np.empty(0, dtype=np.float32)
        self.sample_rate = 16000
    
    def recv(self, frame):
        # Convert audio frame to numpy array
        audio_data = frame.to_ndarray()
        
        # Flatten to mono by taking the mean across channels if necessary (stereo support)
        if audio_data.ndim == 2:
            audio_data = np.mean(audio_data, axis=0)
            
        audio_data = audio_data.astype(np.float32)

        sr = frame.sample_rate
        self.sample_rate = sr
        
        self.audio_buffer = np.concatenate((self.audio_buffer, audio_data))
        
        # Process every ~1 second of audio
        if len(self.audio_buffer) >= sr:
            # Extract exactly 1 second of data
            process_data = self.audio_buffer[-sr:]
            
            # Model prediction (placeholder)
            confidence = detect_deepfake(process_data, sr)
            
            # Downsample for matplotlib visualization to keep it fast
            downsample_factor = max(1, len(process_data) // 1000)
            vis_data = process_data[::downsample_factor]
            
            # Send result securely via Queue to Streamlit main thread
            result_queue.put({"confidence": confidence, "waveform": vis_data})
            
            # Overlap buffer (keep last 0.5s for continuity)
            self.audio_buffer = self.audio_buffer[-sr//2:]
            
        return frame

# Streamlit columns for layout
col1, col2 = st.columns([1, 2])

with col1:
    st.markdown("### 1. Audio Controls")
    st.info("Click 'START' to begin microphone capture.")
    webrtc_ctx = webrtc_streamer(
        key="deepfake-detector",
        mode=WebRtcMode.SENDONLY,
        audio_processor_factory=AudioProcessor,
        media_stream_constraints={"video": False, "audio": True},
    )

with col2:
    st.markdown("### 2. Live Analytics Dashboard")
    # UI Elements placeholders for real-time visualization updates
    status_placeholder = st.empty()
    waveform_placeholder = st.empty()
    
    # Render static initial state
    if not webrtc_ctx.state.playing:
        status_placeholder.markdown(
            f"""
            <div style="background-color: #2b2b2b; padding: 20px; border-radius: 10px; text-align: center; border: 1px solid #444;">
                <h3 style="color: #aaa; margin: 0; font-family: sans-serif;">Waiting for audio stream...</h3>
            </div>
            """,
            unsafe_allow_html=True
        )

# Main loop to consume frames from the audio thread and refresh UI components
if webrtc_ctx.state.playing:
    while True:
        try:
            result = result_queue.get(timeout=1.0)
            confidence = result["confidence"]
            waveform = result["waveform"]
            
            # Update Detection Status Banner
            if confidence > CONFIDENCE_THRESHOLD:
                status_placeholder.markdown(
                    f"""
                    <div style="background-color: #ff4b4b; padding: 20px; border-radius: 10px; text-align: center; border: 2px solid #ff0000; box-shadow: 0 0 15px #ff0000;">
                        <h1 style="color: white; margin: 0; font-family: sans-serif;">⚠️ ALERT: AI VOICE DETECTED</h1>
                        <p style="color: white; font-size: 20px; margin: 5px 0 0 0; font-weight: bold;">Deepfake Confidence: {confidence:.2%}</p>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
            else:
                status_placeholder.markdown(
                    f"""
                    <div style="background-color: #1e1e1e; padding: 20px; border-radius: 10px; text-align: center; border: 2px solid #4caf50;">
                        <h2 style="color: #4caf50; margin: 0; font-family: sans-serif;">✅ REAL VOICE DETECTED</h2>
                        <p style="color: white; font-size: 18px; margin: 5px 0 0 0;">Deepfake Probability: {confidence:.2%}</p>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
                
            # Update Waveform Visualization (matplotlib)
            fig, ax = plt.subplots(figsize=(8, 2))
            fig.patch.set_facecolor('#0E1117') # Streamlit dark mode background match
            ax.set_facecolor('#0E1117')
            
            line_color = "#FF0000" if confidence > CONFIDENCE_THRESHOLD else "#00FF00"
            ax.plot(waveform, color=line_color, linewidth=1.5)
            ax.axis('off')
            ax.set_ylim(-1.0, 1.0) # Standardize waveform amplitude scale visually
            ax.set_title("Live Microphone Waveform", color='white', fontsize=10)
            
            waveform_placeholder.pyplot(fig)
            plt.close(fig)
                
        except queue.Empty:
            if not webrtc_ctx.state.playing:
                break
