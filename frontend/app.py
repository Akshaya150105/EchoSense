import streamlit as st
import requests
import tempfile
import os
import sounddevice as sd
import soundfile as sf
import time
from pathlib import Path

# ============================================================================
# PAGE CONFIGURATION
# ============================================================================
st.set_page_config(
    page_title="VoiceFlow - Speech Intelligence Platform",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================================
# CUSTOM CSS STYLING
# ============================================================================
st.markdown("""
<style>
    /* Main theme colors */
    :root {
        --primary-color: #667eea;
        --secondary-color: #764ba2;
        --success-color: #10b981;
        --error-color: #ef4444;
        --warning-color: #f59e0b;
    }
    
    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    
    /* Custom header styling */
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        margin-bottom: 2rem;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    
    .main-header h1 {
        margin: 0;
        font-size: 2.5rem;
        font-weight: bold;
    }
    
    .main-header p {
        margin: 0.5rem 0 0 0;
        font-size: 1.1rem;
        opacity: 0.9;
    }
    
    /* Status indicators */
    .status-card {
        padding: 1rem;
        border-radius: 8px;
        margin: 0.5rem 0;
        border-left: 4px solid;
    }
    
    .status-online {
        background-color: #d1fae5;
        border-color: #10b981;
        color: #065f46;
    }
    
    .status-offline {
        background-color: #fee2e2;
        border-color: #ef4444;
        color: #991b1b;
    }
    
    /* Custom buttons */
    .stButton>button {
        width: 100%;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.75rem 1.5rem;
        font-size: 1rem;
        font-weight: 600;
        transition: all 0.3s ease;
        box-shadow: 0 2px 4px rgba(0, 0, 0, 0.1);
    }
    
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(102, 126, 234, 0.4);
    }
    
    /* File uploader styling */
    .uploadedFile {
        border: 2px dashed #667eea;
        border-radius: 8px;
        padding: 1rem;
    }
    
    /* Metric cards */
    div[data-testid="metric-container"] {
        background: linear-gradient(135deg, #667eea15 0%, #764ba215 100%);
        border: 1px solid #667eea30;
        border-radius: 8px;
        padding: 1rem;
    }
    
    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background-color: transparent;
    }
    
    .stTabs [data-baseweb="tab"] {
        background-color: #f3f4f6;
        border-radius: 8px 8px 0 0;
        padding: 0.75rem 1.5rem;
        font-weight: 600;
        color: #4b5563;
    }
    
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
    }
    
    /* Progress bars */
    .stProgress > div > div > div > div {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
    }
    
    /* Text area */
    .stTextArea textarea {
        border: 2px solid #e5e7eb;
        border-radius: 8px;
        font-family: 'Courier New', monospace;
    }
    
    /* Alert boxes */
    .alert-box {
        padding: 1rem;
        border-radius: 8px;
        margin: 1rem 0;
        border-left: 4px solid;
    }
    
    .alert-info {
        background-color: #dbeafe;
        border-color: #3b82f6;
        color: #1e40af;
    }
    
    .alert-success {
        background-color: #d1fae5;
        border-color: #10b981;
        color: #065f46;
    }
    
    .alert-warning {
        background-color: #fef3c7;
        border-color: #f59e0b;
        color: #92400e;
    }
    
    .alert-error {
        background-color: #fee2e2;
        border-color: #ef4444;
        color: #991b1b;
    }
    
    /* Segment display */
    .segment-box {
        background-color: #f9fafb;
        border-left: 3px solid #667eea;
        padding: 0.75rem;
        margin: 0.5rem 0;
        border-radius: 4px;
    }
    
    .segment-time {
        color: #667eea;
        font-weight: bold;
        font-size: 0.9rem;
    }
    
    .segment-text {
        color: #1f2937;
        margin-top: 0.25rem;
    }
    
    /* Emotion result card */
    .emotion-card {
        background: linear-gradient(135deg, #667eea10 0%, #764ba210 100%);
        border: 2px solid #667eea30;
        border-radius: 12px;
        padding: 1.5rem;
        margin: 1rem 0;
        text-align: center;
    }
    
    .emotion-emoji {
        font-size: 4rem;
        margin-bottom: 0.5rem;
    }
    
    .emotion-label {
        font-size: 1.5rem;
        font-weight: bold;
        color: #667eea;
        margin-bottom: 0.25rem;
    }
    
    .emotion-confidence {
        font-size: 1.1rem;
        color: #6b7280;
    }
</style>
""", unsafe_allow_html=True)

# ============================================================================
# CONFIGURATION
# ============================================================================
API_BASE_URL =  os.getenv('API_BASE_URL', 'http://localhost:8000')

# Emotion emoji mapping
EMOTION_EMOJIS = {
    "Anger": "😠",
    "Happiness": "😊",
    "Sadness": "😢",
    "Neutral": "😐",
    "ang": "😠",
    "hap": "😊",
    "sad": "😢",
    "neu": "😐"
}

# ============================================================================
# SESSION STATE INITIALIZATION
# ============================================================================
if 'transcription_history' not in st.session_state:
    st.session_state.transcription_history = []
if 'speaker_verification_history' not in st.session_state:
    st.session_state.speaker_verification_history = []
if 'emotion_history' not in st.session_state:
    st.session_state.emotion_history = []

# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================
def check_backend():
    """Check if backend is running"""
    try:
        response = requests.get(f"{API_BASE_URL}/health", timeout=2)
        return response.status_code == 200
    except:
        return False

def transcribe_audio(file_obj):
    """Send audio to backend for transcription"""
    try:
        files = {"audio": file_obj}
        response = requests.post(f"{API_BASE_URL}/api/transcribe", files=files)
        
        if response.status_code == 200:
            return response.json()
        else:
            error_detail = response.json().get("detail", "Unknown error")
            st.error(f"❌ Transcription failed: {error_detail}")
            return None
    except requests.exceptions.ConnectionError:
        st.error("❌ Cannot connect to backend. Please start the FastAPI server!")
        return None
    except Exception as e:
        st.error(f"❌ Error: {str(e)}")
        return None

def verify_speaker_api(file1, file2, threshold):
    """Verify if two audio files are from the same speaker"""
    try:
        files = {
            "audio_1": file1,
            "audio_2": file2
        }
        params = {"threshold": threshold}
        
        response = requests.post(
            f"{API_BASE_URL}/api/verify-speaker",
            files=files,
            params=params
        )
        
        if response.status_code == 200:
            return response.json()
        else:
            error_detail = response.json().get("detail", "Unknown error")
            st.error(f"❌ Verification failed: {error_detail}")
            return None
    except requests.exceptions.ConnectionError:
        st.error("❌ Cannot connect to backend. Please start the FastAPI server!")
        return None
    except Exception as e:
        st.error(f"❌ Error: {str(e)}")
        return None

def detect_emotion_simple_api(file_obj):
    """Simple emotion detection"""
    try:
        files = {"audio": file_obj}
        response = requests.post(f"{API_BASE_URL}/api/detect-emotion", files=files)
        
        if response.status_code == 200:
            return response.json()
        else:
            st.error(f"Error: {response.json().get('detail', 'Unknown error')}")
            return None
    except requests.exceptions.ConnectionError:
        st.error("Cannot connect to backend!")
        return None
    except Exception as e:
        st.error(f"Error: {str(e)}")
        return None

def detect_emotion_advanced_api(file_obj):
    """Advanced multi-modal emotion detection"""
    try:
        files = {"audio": file_obj}
        response = requests.post(f"{API_BASE_URL}/api/detect-emotion-advanced", files=files)
        
        if response.status_code == 200:
            return response.json()
        else:
            st.error(f"Error: {response.json().get('detail', 'Unknown error')}")
            return None
    except requests.exceptions.ConnectionError:
        st.error("Cannot connect to backend!")
        return None
    except Exception as e:
        st.error(f"Error: {str(e)}")
        return None

def detect_emotion_audio_api(file_obj):
    """Audio-based emotion detection"""
    try:
        files = {"audio": file_obj}
        response = requests.post(f"{API_BASE_URL}/api/detect-emotion-audio", files=files)
        
        if response.status_code == 200:
            return response.json()
        else:
            st.error(f"Error: {response.json().get('detail', 'Unknown error')}")
            return None
    except Exception as e:
        st.error(f"Error: {str(e)}")
        return None

def detect_emotion_text_api(file_obj):
    """Text-based emotion detection"""
    try:
        files = {"audio": file_obj}
        response = requests.post(f"{API_BASE_URL}/api/detect-emotion-text", files=files)
        
        if response.status_code == 200:
            return response.json()
        else:
            st.error(f"Error: {response.json().get('detail', 'Unknown error')}")
            return None
    except Exception as e:
        st.error(f" Error: {str(e)}")
        return None
def display_emotion_result(result):
    """Display simple emotion detection results"""
    
    # Extract data
    emotion = result.get("emotion", "unknown")
    scores = result.get("scores", {})
    method = result.get("method", "simple")
    
    # Calculate confidence as max score if not provided
    if "confidence" in result:
        confidence = result["confidence"]
    else:
        confidence = max(scores.values()) if scores else 0.0
    
    # Get emoji
    emoji = EMOTION_EMOJIS.get(emotion, "🎭")
    
    # Success message
    st.markdown("""
    <div class="alert-box alert-success">
        <strong>✅ Emotion Analysis Complete!</strong>
    </div>
    """, unsafe_allow_html=True)
    
    # Main emotion card
    st.markdown(f"""
    <div class="emotion-card">
        <div class="emotion-emoji">{emoji}</div>
        <div class="emotion-label">{emotion.upper()}</div>
        <div class="emotion-confidence">Confidence: {confidence:.2%}</div>
    </div>
    """, unsafe_allow_html=True)
    
    # Detailed scores
    if scores:
        st.subheader("📊 Emotion Breakdown")
        
        sorted_emotions = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        
        for emotion_name, score in sorted_emotions:
            # Get emoji for this emotion
            emoji_icon = EMOTION_EMOJIS.get(
                emotion_name,
                EMOTION_EMOJIS.get(emotion_name.capitalize(), "🎭")
            )
            
            col1, col2 = st.columns([1, 5])
            
            with col1:
                st.markdown(f"<h2 style='text-align: center; margin: 0;'>{emoji_icon}</h2>", 
                           unsafe_allow_html=True)
            
            with col2:
                st.progress(
                    score,
                    text=f"**{emotion_name.title()}**: {score:.2%}"
                )
    else:
        st.info("ℹ️ Detailed emotion scores not available")
    
    # Additional metrics
    st.markdown("---")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Primary Emotion", emotion.title())
    
    with col2:
        st.metric("Confidence Level", f"{confidence:.2%}")
    
    with col3:
        # Determine confidence level description
        if confidence > 0.8:
            level = "Very High"
        elif confidence > 0.6:
            level = "High"
        elif confidence > 0.4:
            level = "Moderate"
        else:
            level = "Low"
        st.metric("Assessment", level)
    
    # Method info
    st.info(f"🔬 Analysis Method: **{method}**")
    
    # Add to history
    st.session_state.emotion_history.append({
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "emotion": emotion,
        "confidence": confidence,
        "method": method
    })
def record_audio(duration=5, sample_rate=44100):
    """Record audio from microphone"""
    try:
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        # Recording
        audio_data = sd.rec(
            int(duration * sample_rate),
            samplerate=sample_rate,
            channels=1,
            dtype='float32'
        )
        
        # Progress animation
        for i in range(duration):
            progress_bar.progress((i + 1) / duration)
            status_text.info(f"🎙️ Recording... {i + 1}/{duration} seconds")
            time.sleep(1)
        
        sd.wait()
        progress_bar.empty()
        status_text.success("✅ Recording complete!")
        time.sleep(0.5)
        status_text.empty()
        
        return audio_data, sample_rate
    except Exception as e:
        st.error(f"❌ Recording error: {str(e)}")
        return None, None

# ============================================================================
# DISPLAY FUNCTIONS
# ============================================================================
def display_transcription_result(result):
    """Display transcription results in a beautiful format"""
    
    # Success message
    st.markdown("""
    <div class="alert-box alert-success">
        <strong>✅ Transcription Completed Successfully!</strong>
    </div>
    """, unsafe_allow_html=True)
    
    # Main transcript
    st.subheader("📝 Transcript")
    st.text_area(
        "Transcribed Text",
        result["text"],
        height=150,
        key=f"transcript_{time.time()}"
    )
    
    # Metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(
            "🌍 Language",
            result.get("language", "Unknown").upper()
        )
    
    with col2:
        st.metric(
            "⏱️ Duration",
            f"{result.get('duration', 0):.2f}s"
        )
    
    with col3:
        word_count = len(result["text"].split())
        st.metric(
            "📊 Words",
            word_count
        )
    
    with col4:
        char_count = len(result["text"])
        st.metric(
            "🔤 Characters",
            char_count
        )
    
    # Segments (if available)
    if "segments" in result and result["segments"]:
        st.subheader("🎬 Timestamped Segments")
        
        for i, segment in enumerate(result["segments"]):
            st.markdown(f"""
            <div class="segment-box">
                <div class="segment-time">
                    ⏰ [{segment['start']:.2f}s → {segment['end']:.2f}s]
                </div>
                <div class="segment-text">
                    {segment['text']}
                </div>
            </div>
            """, unsafe_allow_html=True)
    
    # Add to history
    st.session_state.transcription_history.append({
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "text": result["text"],
        "language": result.get("language", "unknown"),
        "duration": result.get("duration", 0)
    })

def display_emotion_result_advanced(result):
    """Display advanced multi-modal emotion detection results"""
    
    st.markdown("""
    <div class="alert-box alert-success">
        <strong>✅ Multi-Modal Emotion Analysis Complete!</strong>
    </div>
    """, unsafe_allow_html=True)
    
    # Tabs for different views
    tab1, tab2, tab3, tab4 = st.tabs([
        "🎯 Final Result",
        "🎵 Audio Emotion",
        "📝 Text Sentiment",
        "🔬 Acoustic Features"
    ])
    
    # Tab 1: Final Result
    with tab1:
        fusion = result.get("final_result", {})
        emotion = fusion.get("final_sentiment", "unknown")
        confidence = fusion.get("confidence", 0.0)
        transcript = fusion.get("transcript", "")
        
        emoji = EMOTION_EMOJIS.get(emotion, "🎭")
        
        st.markdown(f"""
        <div class="emotion-card">
            <div class="emotion-emoji">{emoji}</div>
            <div class="emotion-label">{emotion.upper()}</div>
            <div class="emotion-confidence">Confidence: {confidence:.2%}</div>
        </div>
        """, unsafe_allow_html=True)
        
        st.subheader("📝 Transcript")
        st.info(transcript)
        
        st.subheader("🔬 Analysis Method")
        st.markdown("""
        This result combines:
        - **70%** Text sentiment (what was said)
        - **30%** Acoustic features (how it was said)
        
        This approach helps detect sarcasm and complex emotions!
        """)
    
    # Tab 2: Audio Emotion
    with tab2:
        audio_emotion = result.get("audio_emotion", {})
        emotion = audio_emotion.get("emotion", "unknown")
        scores = audio_emotion.get("scores", {})
        
        st.subheader("🎵 Audio-Based Emotion (wav2vec2)")
        st.metric("Predicted Emotion", emotion.title())
        
        if scores:
            st.subheader("Score Breakdown")
            for emo, score in sorted(scores.items(), key=lambda x: x[1], reverse=True):
                st.progress(score, text=f"**{emo.title()}**: {score:.2%}")
    
    # Tab 3: Text Sentiment
    with tab3:
        text_sentiment = result.get("text_sentiment", {})
        label = text_sentiment.get("label", "unknown")
        score = text_sentiment.get("score", 0.0)
        transcript = text_sentiment.get("transcript", "")
        
        st.subheader("📝 Text-Based Sentiment")
        
        col1, col2 = st.columns(2)
        col1.metric("Sentiment", label.title())
        col2.metric("Confidence", f"{score:.2%}")
        
        st.subheader("Transcript")
        st.text_area("What was said:", transcript, height=100)
    
    # Tab 4: Acoustic Features
    with tab4:
        acoustic = result.get("acoustic_features", {})
        energy = acoustic.get("energy", 0.0)
        pitch = acoustic.get("pitch", 0.0)
        activation = acoustic.get("acoustic_activation", 0.0)
        
        st.subheader("🔊 Acoustic Analysis")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Energy/Loudness", f"{energy:.4f}")
            st.caption("Higher = More intense")
        
        with col2:
            st.metric("Average Pitch (Hz)", f"{pitch:.2f}")
            st.caption("Higher = More excitement")
        
        with col3:
            st.metric("Activation Level", f"{activation:.2%}")
            st.caption("Combined metric")
        
        st.markdown("---")
        st.info("""
        **Acoustic Features Interpretation:**
        - High energy + High pitch = Excitement/Anger
        - Low energy + Low pitch = Sadness/Calmness
        - Mismatch with text = Possible sarcasm
        """)
    
    # Add to history
    st.session_state.emotion_history.append({
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "emotion": fusion.get("final_sentiment", "unknown"),
        "confidence": fusion.get("confidence", 0.0),
        "method": "multi-modal"
    })

def display_speaker_verification_result(result):
    """Display speaker verification results"""
    
    similarity = result["similarity_score"]
    same_speaker = result["same_speaker"]
    
    # Result card
    if same_speaker:
        st.markdown("""
        <div class="alert-box alert-success">
            <h3>✅ SAME SPEAKER DETECTED</h3>
            <p>The audio samples are likely from the same person.</p>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="alert-box alert-error">
            <h3>❌ DIFFERENT SPEAKERS DETECTED</h3>
            <p>The audio samples are likely from different people.</p>
        </div>
        """, unsafe_allow_html=True)
    
    # Similarity score
    col1, col2, col3 = st.columns([1, 2, 1])
    
    with col2:
        st.metric(
            "🎯 Similarity Score",
            f"{similarity:.4f}",
            delta=f"{similarity - result.get('threshold', 0.75):.4f}" if same_speaker else None
        )
        
        # Visual similarity bar
        st.progress(similarity, text=f"Similarity: {similarity:.2%}")
    
    # Add to history
    st.session_state.speaker_verification_history.append({
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "similarity": similarity,
        "same_speaker": same_speaker
    })

# ============================================================================
# SIDEBAR
# ============================================================================
with st.sidebar:
    # Logo/Header
    st.markdown("""
    <div style="text-align: center; padding: 1rem 0;">
        <h1 style="color: #667eea;">🎙️ VoiceFlow</h1>
        <p style="color: #6b7280; font-size: 0.9rem;">Speech Intelligence Platform</p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Backend Status
    st.subheader("🔌 System Status")
    
    backend_status = check_backend()
    
    if backend_status:
        st.markdown("""
        <div class="status-card status-online">
            <strong>✅ Backend Online</strong><br>
            <small>All systems operational</small>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="status-card status-offline">
            <strong>❌ Backend Offline</strong><br>
            <small>Start backend server</small>
        </div>
        """, unsafe_allow_html=True)
        
        with st.expander("🛠️ How to start backend"):
            st.code("""
cd backend
python main.py
            """, language="bash")
    
    st.markdown("---")
    
    # Recording Settings
    st.subheader("⚙️ Recording Settings")
    recording_duration = st.slider(
        "Duration (seconds)",
        min_value=2,
        max_value=30,
        value=5,
        step=1
    )
    
    st.markdown("---")
    
    # Speaker Verification Settings
    st.subheader("🎯 Verification Settings")
    verification_threshold = st.slider(
        "Similarity Threshold",
        min_value=0.60,
        max_value=0.95,
        value=0.75,
        step=0.01,
        help="Higher threshold = stricter matching"
    )
    
    st.markdown("---")
    
    # Statistics
    st.subheader("📊 Session Statistics")
    st.metric("Transcriptions", len(st.session_state.transcription_history))
    st.metric("Verifications", len(st.session_state.speaker_verification_history))
    st.metric("Emotion Analyses", len(st.session_state.emotion_history))
    
    st.markdown("---")
    
    # About
    with st.expander("ℹ️ About"):
        st.markdown("""
        **VoiceFlow v1.0**
        
        A comprehensive speech intelligence platform featuring:
        
        - 🎙️ **ASR**: Whisper-powered transcription
        - 🧑‍🤝‍🧑 **Speaker Verification**: ECAPA-TDNN
        - 😊 **Emotion Recognition**: SpeechBrain
        
        Built with FastAPI + Streamlit
        """)

# ============================================================================
# MAIN CONTENT
# ============================================================================

# Header
st.markdown("""
<div class="main-header">
    <h1>🎙️ VoiceFlow Speech Intelligence</h1>
    <p>Advanced Speech Recognition • Speaker Verification • Emotion Analysis</p>
</div>
""", unsafe_allow_html=True)

# Main tabs
tab1, tab2, tab3, tab4 = st.tabs([
    "🎙️ Speech-to-Text",
    "🧑‍🤝‍🧑 Speaker Verification",
    "😊 Emotion Recognition",
    "📚 History"
])

# ============================================================================
# TAB 1: SPEECH-TO-TEXT (ASR)
# ============================================================================
with tab1:
    st.header("🎙️ Automatic Speech Recognition")
    st.caption("Convert speech to text using state-of-the-art Whisper model")
    
    st.markdown("---")
    
    # Sub-tabs for different input methods
    subtab1, subtab2 = st.tabs(["🎤 Record Audio", "📁 Upload Audio"])
    
    # Record Audio
    with subtab1:
        st.subheader("Record from Microphone")
        
        st.info(f"📍 Recording will last for **{recording_duration} seconds**. Click the button and start speaking!")
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            if st.button("🔴 Start Recording", use_container_width=True, type="primary"):
                audio_data, sample_rate = record_audio(recording_duration)
                
                if audio_data is not None:
                    # Save to temporary file
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_file:
                        sf.write(tmp_file.name, audio_data, sample_rate)
                        tmp_path = tmp_file.name
                    
                    # Show audio player
                    st.audio(tmp_path)
                    
                    # Transcribe
                    with st.spinner("🔄 Transcribing your speech..."):
                        with open(tmp_path, "rb") as audio_file:
                            result = transcribe_audio(audio_file)
                    
                    # Clean up
                    os.unlink(tmp_path)
                    
                    # Display result
                    if result:
                        display_transcription_result(result)
        
        with col2:
            st.metric("Duration", f"{recording_duration}s", help="Adjust in sidebar")
    
    # Upload Audio
    with subtab2:
        st.subheader("Upload Audio File")
        
        uploaded_file = st.file_uploader(
            "Choose an audio file",
            type=["wav", "mp3", "m4a", "flac", "ogg"],
            help="Supported formats: WAV, MP3, M4A, FLAC, OGG"
        )
        
        if uploaded_file:
            # Display file info
            file_size = uploaded_file.size / 1024  # KB
            st.success(f"✅ File loaded: **{uploaded_file.name}** ({file_size:.2f} KB)")
            
            # Audio player
            st.audio(uploaded_file)
            
            # Transcribe button
            if st.button("🚀 Transcribe Audio", use_container_width=True, type="primary"):
                with st.spinner("🔄 Processing audio file..."):
                    uploaded_file.seek(0)
                    result = transcribe_audio(uploaded_file)
                
                if result:
                    display_transcription_result(result)

# ============================================================================
# TAB 2: SPEAKER VERIFICATION
# ============================================================================
with tab2:
    st.header("🧑‍🤝‍🧑 Speaker Verification")
    st.caption("Verify if two audio samples are from the same speaker")
    
    st.markdown("---")
    
    st.info(f"🎯 Current threshold: **{verification_threshold:.2f}** (adjust in sidebar)")
    
    # Upload two audio files
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("👤 Speaker A")
        audio_a = st.file_uploader(
            "Upload first audio sample",
            type=["wav", "mp3", "m4a", "flac"],
            key="speaker_a"
        )
        
        if audio_a:
            st.audio(audio_a)
            st.caption(f"📄 {audio_a.name}")
    
    with col2:
        st.subheader("👤 Speaker B")
        audio_b = st.file_uploader(
            "Upload second audio sample",
            type=["wav", "mp3", "m4a", "flac"],
            key="speaker_b"
        )
        
        if audio_b:
            st.audio(audio_b)
            st.caption(f"📄 {audio_b.name}")
    
    # Verify button
    if audio_a and audio_b:
        st.markdown("---")
        
        if st.button("🔍 Verify Speakers", use_container_width=True, type="primary"):
            with st.spinner("🔄 Analyzing voice patterns..."):
                audio_a.seek(0)
                audio_b.seek(0)
                result = verify_speaker_api(audio_a, audio_b, verification_threshold)
            
            if result:
                display_speaker_verification_result(result)
    else:
        st.warning("⚠️ Please upload both audio samples to proceed")

# ============================================================================
# TAB 3: EMOTION RECOGNITION
# ============================================================================
# Replace the emotion tab (tab3) with this:

with tab3:
    st.header("😊 Speech Emotion Recognition")
    st.caption("Detect emotions from speech using multiple analysis methods")
    
    st.markdown("---")
    
    # Method selection
    col1, col2 = st.columns([3, 1])
    
    with col1:
        st.info("🎭 Choose analysis method:")
    
    with col2:
        analysis_method = st.selectbox(
            "Method",
            ["Simple", "Advanced (Multi-Modal)", "Audio Only", "Text Only"],
            label_visibility="collapsed"
        )
    
    # Method descriptions
    if analysis_method == "Simple":
        st.markdown("""
        **Simple Method**: Fast emotion detection using wav2vec2
        - ⚡ Fastest processing
        - 🎯 Good for basic emotions
        """)
    elif analysis_method == "Advanced (Multi-Modal)":
        st.markdown("""
        **Advanced Method**: Combines audio + text + acoustic features
        - 🔬 Most accurate
        - 🎭 Detects sarcasm
        - 📊 Comprehensive analysis
        """)
    elif analysis_method == "Audio Only":
        st.markdown("""
        **Audio Only**: Analyzes pitch, energy, and tone
        - 🎵 Focuses on "how" it was said
        - 📈 Acoustic features analysis
        """)
    else:
        st.markdown("""
        **Text Only**: Sentiment from transcribed text
        - 📝 Focuses on "what" was said
        - 💬 Text-based sentiment
        """)
    
    st.markdown("---")
    
    emotion_audio = st.file_uploader(
        "Choose an audio file for emotion analysis",
        type=["wav", "mp3", "m4a", "flac"],
        key="emotion_audio"
    )
    
    if emotion_audio:
        file_size = emotion_audio.size / 1024
        st.success(f"✅ File loaded: **{emotion_audio.name}** ({file_size:.2f} KB)")
        
        st.audio(emotion_audio)
        
        if st.button("🎭 Analyze Emotion", use_container_width=True, type="primary"):
            with st.spinner(f"🔄 Analyzing with {analysis_method} method..."):
                emotion_audio.seek(0)
                
                if analysis_method == "Simple":
                    result = detect_emotion_simple_api(emotion_audio)
                    if result:
                        display_emotion_result(result)
                
                elif analysis_method == "Advanced (Multi-Modal)":
                    result = detect_emotion_advanced_api(emotion_audio)
                    if result:
                        display_emotion_result_advanced(result)
                
                elif analysis_method == "Audio Only":
                    result = detect_emotion_audio_api(emotion_audio)
                    if result:
                        st.subheader("🎵 Acoustic Features")
                        col1, col2, col3 = st.columns(3)
                        
                        col1.metric("Energy", f"{result.get('energy', 0):.4f}")
                        col2.metric("Pitch (Hz)", f"{result.get('pitch', 0):.2f}")
                        col3.metric("Activation", f"{result.get('acoustic_activation', 0):.2%}")
                
                elif analysis_method == "Text Only":
                    result = detect_emotion_text_api(emotion_audio)
                    if result:
                        st.subheader("📝 Text Sentiment Analysis")
                        
                        col1, col2 = st.columns(2)
                        col1.metric("Sentiment", result.get('text_label', 'unknown').title())
                        col2.metric("Confidence", f"{result.get('text_score', 0):.2%}")
                        
                        st.text_area("Transcript", result.get('text', ''), height=150)
# ============================================================================
# TAB 4: HISTORY
# ============================================================================
with tab4:
    st.header("📚 Session History")
    st.caption("View all activities from this session")
    
    st.markdown("---")
    
    # History sub-tabs
    hist_tab1, hist_tab2, hist_tab3 = st.tabs([
        "📝 Transcriptions",
        "🧑‍🤝‍🧑 Verifications",
        "😊 Emotions"
    ])
    
    # Transcription History
    with hist_tab1:
        if st.session_state.transcription_history:
            st.subheader(f"Total Transcriptions: {len(st.session_state.transcription_history)}")
            
            for i, item in enumerate(reversed(st.session_state.transcription_history)):
                with st.expander(f"🕐 {item['timestamp']} - {item['language'].upper()}"):
                    st.text_area(
                        "Transcript",
                        item['text'],
                        height=100,
                        key=f"hist_trans_{i}"
                    )
                    
                    col1, col2 = st.columns(2)
                    col1.metric("Duration", f"{item['duration']:.2f}s")
                    col2.metric("Words", len(item['text'].split()))
        else:
            st.info("📭 No transcription history yet. Start by transcribing some audio!")
    
    # Verification History
    with hist_tab2:
        if st.session_state.speaker_verification_history:
            st.subheader(f"Total Verifications: {len(st.session_state.speaker_verification_history)}")
            
            for i, item in enumerate(reversed(st.session_state.speaker_verification_history)):
                result_icon = "✅" if item['same_speaker'] else "❌"
                result_text = "Same Speaker" if item['same_speaker'] else "Different Speakers"
                
                with st.expander(f"{result_icon} {item['timestamp']} - {result_text}"):
                    st.metric("Similarity Score", f"{item['similarity']:.4f}")
                    st.progress(item['similarity'], text=f"{item['similarity']:.2%}")
        else:
            st.info("📭 No verification history yet. Start by verifying some speakers!")
    
    # Emotion History
    with hist_tab3:
        if st.session_state.emotion_history:
            st.subheader(f"Total Analyses: {len(st.session_state.emotion_history)}")
            
            for i, item in enumerate(reversed(st.session_state.emotion_history)):
                emoji = EMOTION_EMOJIS.get(item['emotion'], "🎭")
                
                with st.expander(f"{emoji} {item['timestamp']} - {item['emotion']}"):
                    st.metric("Confidence", f"{item['confidence']:.2%}")
                    st.progress(item['confidence'], text=f"{item['confidence']:.2%}")
        else:
            st.info("📭 No emotion analysis history yet. Start by analyzing some audio!")
    
    # Clear history button
    st.markdown("---")
    if st.button("🗑️ Clear All History", type="secondary"):
        st.session_state.transcription_history = []
        st.session_state.speaker_verification_history = []
        st.session_state.emotion_history = []
        st.success("✅ History cleared!")
        st.rerun()

# ============================================================================
# FOOTER
# ============================================================================
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #6b7280; padding: 2rem 0;">
    <p style="margin: 0;">
        <strong>VoiceFlow v1.0</strong> | Built with ❤️ using FastAPI & Streamlit
    </p>
    <p style="margin: 0.5rem 0 0 0; font-size: 0.9rem;">
        🎙️ ASR • 🧑‍🤝‍🧑 Speaker Verification • 😊 Emotion Recognition
    </p>
</div>
""", unsafe_allow_html=True)