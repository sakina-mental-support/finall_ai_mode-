import os
import shutil
from typing import List, Optional
from fastapi import FastAPI, File, UploadFile, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv

# Load environment variables (like OPENAI_API_KEY)
load_dotenv()

# Import our AI microservices
from ai_services.emotion_detector import EmotionDetector
from ai_services.exercise_engine import ExerciseEngine
from ai_services.chatbot import ChatbotEngine
from ai_services.audio_processor import AudioProcessor

app = FastAPI(
    title="Sakina AI Engine",
    description="Microservice handling Emotion Detection, LLM Chatting, and Voice Processing",
    version="1.0.0"
)

# Allow CORS for frontend/backend communication
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Singleton Instances of Models ---
# We instantiate these once when the app starts
emotion_detector = EmotionDetector()
exercise_engine = ExerciseEngine()
chatbot_engine = ChatbotEngine()
audio_processor = AudioProcessor()

# --- Schemas ---
class ChatMessage(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):
    user_message: str
    history: Optional[List[ChatMessage]] = []
    
class EmotionRequest(BaseModel):
    text: str

class ChatResponse(BaseModel):
    response: str
    emotion: str
    confidence: float
    exercise: dict

# --- Endpoints ---

@app.get("/")
def read_root():
    return {"message": "Sakina AI Engine is running. See /docs for API details."}

@app.post("/emotion")
def analyze_emotion(request: EmotionRequest):
    """
    Analyzes the emotional state of the provided text.
    Returns the emotion label and confidence score.
    """
    result = emotion_detector.detect_emotion(request.text)
    return result

@app.post("/chat", response_model=ChatResponse)
def process_chat(request: ChatRequest):
    """
    Main integrated endpoint:
    1. Detects emotion of the user's message
    2. Retrieves a personalized exercise based on that emotion
    3. Prompts the LLM (OpenAI) with the history, emotion, and exercise
    4. Returns the full integrated response.
    """
    # 1. Detect Emotion
    emotion_result = emotion_detector.detect_emotion(request.user_message)
    emotion_label = emotion_result.get("emotion", "neutral")
    confidence = emotion_result.get("confidence", 0.0)
    
    # 2. Get Exercise
    exercise = exercise_engine.get_exercise_for_emotion(emotion_label)
    
    # 3. Generate response with LLM
    # We pass history as dictionaries
    history_dicts = [h.model_dump() for h in request.history] if request.history else []
    
    bot_response = chatbot_engine.generate_response(
        user_message=request.user_message,
        emotion=emotion_label,
        exercise=exercise,
        chat_history=history_dicts
    )
    
    return {
        "response": bot_response,
        "emotion": emotion_label,
        "confidence": float(confidence),
        "exercise": exercise
    }

@app.post("/voice-to-text")
async def process_voice(file: UploadFile = File(...)):
    """
    Receives an audio file (e.g., .wav, .mp3, .m4a) and transcribes it using Whisper.
    """
    if not audio_processor.is_ready:
        raise HTTPException(status_code=503, detail="Speech model is not initialized.")
        
    # Save the uploaded file temporarily
    temp_file_path = f"temp_{file.filename}"
    try:
        with open(temp_file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
            
        # Transcribe
        text = audio_processor.transcribe_audio(temp_file_path)
        return {"text": text}
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        # Cleanup
        if os.path.exists(temp_file_path):
            os.remove(temp_file_path)
