from fastapi import FastAPI, UploadFile
from backend.emotion.voice import analyze_voice
from backend.emotion.face import analyze_face
from backend.emotion.text import analyze_text
from backend.llm.engine import get_llm_response
from backend.utils.combine import combine_scores

app = FastAPI()

@app.get("/")
async def home():
    return {"message": "Backend Running Successfully 🚀"}

@app.post("/emotion/voice")
async def voice_emotion(file: UploadFile):
    result = analyze_voice(await file.read())
    return result

@app.post("/emotion/face")
async def face_emotion(file: UploadFile):
    result = analyze_face(await file.read())
    return result

@app.post("/emotion/text")
async def text_emotion(payload: dict):
    return analyze_text(payload["text"])

@app.post("/llm/respond")
async def llm_reply(payload: dict):
    emotions = payload["emotions"]
    user_msg = payload["message"]

    final_score = combine_scores(emotions)
    reply = get_llm_response(final_score, user_msg)

    return {"reply": reply, "emotion_score": final_score}
