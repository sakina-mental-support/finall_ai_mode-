import streamlit as st
import os
import tempfile
from dotenv import load_dotenv

# Import our customized AI modules
from ai_services.emotion_detector import EmotionDetector
from ai_services.exercise_engine import ExerciseEngine
from ai_services.chatbot import ChatbotEngine
from ai_services.audio_processor import AudioProcessor

# Load API keys
load_dotenv()

# Page configuration
st.set_page_config(page_title="Sakina AI Support", page_icon="🧘", layout="centered")

# --- INITIALIZE MODELS FAST IN CACHE ---
@st.cache_resource(show_spinner=False)
def load_models():
    return {
        "emotion": EmotionDetector(),
        "exercise": ExerciseEngine(),
        "chat": ChatbotEngine(),
        "audio": AudioProcessor()
    }

models = load_models()

# --- INITIALIZE SESSION STATE ---
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
    
# --- PREMIUM UI EXPERIENCES (GLASSMORPHISM & ANIMATIONS) ---
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600&display=swap');
    
    * {font-family: 'Outfit', sans-serif;}
    
    .stApp {
        background: radial-gradient(circle at top left, #1a2a6c, #b21f1f, #fdbb2d);
        background-attachment: fixed;
    }
    
    /* Hide default streamlit elements */
    header {visibility: hidden;}
    footer {visibility: hidden;}
    
    .title-container {
        text-align: center;
        padding: 2rem 0;
        color: white;
        text-shadow: 0 4px 10px rgba(0,0,0,0.5);
    }
    .title-container h1 { font-size: 3.5rem; font-weight: 600; margin-bottom: 0px;}
    .title-container p { font-size: 1.2rem; font-weight: 300; opacity: 0.9;}
    
    /* Modern Glass Chat Bubbles */
    .chat-bubble {
        padding: 1.5rem;
        border-radius: 20px;
        margin-bottom: 1.5rem;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.3);
        backdrop-filter: blur(16px);
        -webkit-backdrop-filter: blur(16px);
        border: 1px solid rgba(255, 255, 255, 0.18);
        color: white;
        animation: fadeIn 0.5s ease-out;
    }
    .chat-bubble.user {
        background: rgba(255, 255, 255, 0.1);
        border-left: 5px solid #fdbb2d;
        margin-left: 20%;
    }
    .chat-bubble.ai {
        background: rgba(0, 0, 0, 0.3);
        border-left: 5px solid #2ecc71;
        margin-right: 20%;
    }
    
    /* Emotion Badge */
    .emotion-badge {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 12px;
        background: rgba(255,255,255,0.2);
        font-size: 0.8rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 1px;
        margin-bottom: 10px;
    }
    
    .exercise-box {
        margin-top: 15px;
        padding: 15px;
        background: rgba(255, 255, 255, 0.05);
        border-radius: 10px;
        border-left: 3px solid #3498db;
    }
    
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(10px); }
        to { opacity: 1; transform: translateY(0); }
    }
    
    /* Dark Theme inputs */
    div[data-baseweb="textarea"] > div, div[data-baseweb="input"] > div {
        background-color: rgba(0,0,0,0.5) !important;
        border-radius: 15px;
        color: white;
    }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class='title-container'>
    <h1>Sakina AI</h1>
    <p>Personalized Emotional Intelligence Chatbot</p>
</div>
""", unsafe_allow_html=True)

# --- CHAT HISTORY RENDER ---
for msg in st.session_state.chat_history:
    if msg["role"] == "user":
        st.markdown(f"<div class='chat-bubble user'><strong>You</strong><br>{msg['content']}</div>", unsafe_allow_html=True)
    else:
        emotion_html = f"<span class='emotion-badge'>{msg['emotion']}</span>" if "emotion" in msg else ""
        st.markdown(f"""
        <div class='chat-bubble ai'>
            {emotion_html}<br>
            <strong>Sakina</strong><br>{msg['content']}
        </div>
        """, unsafe_allow_html=True)

# --- PROCESS USER INPUT ---
def process_message(text_input):
    with st.spinner("Sakina is understanding your feelings..."):
        # 1. Detect Emotion
        emotion_raw = models["emotion"].detect_emotion(text_input)
        emotion = emotion_raw.get("emotion", "neutral")
        
        # 2. Map to Exercise
        exercise = models["exercise"].get_exercise_for_emotion(emotion)
        
        # 3. Generate Smart Response
        response = models["chat"].generate_response(
            text_input, 
            emotion, 
            exercise, 
            st.session_state.chat_history
        )
        
        # 4. Save to history
        st.session_state.chat_history.append({"role": "user", "content": text_input})
        st.session_state.chat_history.append({"role": "ai", "content": response, "emotion": emotion})
        st.rerun()

st.markdown("---")
# Layout Tabs for Voice vs Text
tab1, tab2 = st.tabs(["💬 Text Chat", "🎤 Voice Input"])

with tab1:
    text_input = st.chat_input("How are you feeling today?", key="text_input")
    if text_input:
        process_message(text_input)

with tab2:
    st.markdown("**Speak naturally. I'm listening...**")
    audio_value = st.audio_input("Record Voice", key="voice_input")
    if audio_value:
        with st.spinner("Transcribing your voice..."):
            # Save audio temporarily for Whisper model
            with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_file:
                tmp_file.write(audio_value.getvalue())
                tmp_path = tmp_file.name
            
            # Predict text via Whisper
            try:
                transcribed_text = models["audio"].transcribe_audio(tmp_path)
                os.remove(tmp_path)
                
                # Feedback to user
                st.success(f'Transcribed: "{transcribed_text}"')
                if st.button("Send Transcribed Text"):
                    process_message(transcribed_text)
                    
            except Exception as e:
                st.error(f"Error reading voice: {e}")
