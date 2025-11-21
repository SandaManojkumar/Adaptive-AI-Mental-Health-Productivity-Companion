import streamlit as st
import requests



# --- CONFIG ---
API_URL = "http://localhost:8000"   # Change if you use ngrok

st.set_page_config(page_title="AI Wellness Companion", layout="wide")

st.title("🧠 Adaptive AI Mental Health & Productivity Companion")

st.write("This app analyzes **Voice + Face + Text** to understand your emotional state.")

# ============================
# 💬 TEXT EMOTION ANALYSIS
# ============================

st.header("💬 Text Emotion Analysis")

# Input Box
text_input = st.text_area(
    "Type your message here:",
    placeholder="How are you feeling today?"
)

# Create a placeholder to display output directly below
output_box = st.empty()

# Button
if st.button("Analyze Text Emotion"):
    if text_input.strip() == "":
        output_box.warning("⚠ Please enter some text before analyzing.")
    else:
        try:
            response = requests.post(
                f"{API_URL}/emotion/text",
                json={"text": text_input}
            )

            result = response.json()

            # Show result right below the input box
            output_box.markdown("### 🧾 Predicted Emotion:")
            output_box.json(result)

        except Exception as e:
            output_box.error(f"Error connecting to backend: {e}")
# ==================================================
# LIVE WEBCAM EMOTION DETECTION
# ==================================================
st.header("🎥 Live Webcam Emotion Detection")

from streamlit_webrtc import webrtc_streamer, VideoTransformerBase
import cv2
import numpy as np
import requests
import av

class FaceEmotionDetector(VideoTransformerBase):
    def transform(self, frame):
        img = frame.to_ndarray(format="bgr24")

        # Convert frame to image bytes
        success, encoded_img = cv2.imencode(".jpg", img)
        if not success:
            return img

        try:
            response = requests.post(
                f"{API_URL}/emotion/face",
                files={"file": ("frame.jpg", encoded_img.tobytes(), "image/jpeg")},
                timeout=1
            )

            data = response.json()

            # Add overlay text
            txt = str(data)
            cv2.putText(
                img, txt, (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (0, 255, 0), 2
            )

        except Exception as e:
            cv2.putText(
                img, "Error contacting backend",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (0, 0, 255), 2
            )

        return img

webrtc_streamer(
    key="face-emotion",
    video_transformer_factory=FaceEmotionDetector,
    media_stream_constraints={"video": True, "audio": False},
)


# ============================
# AI RESPONSE (LLM)
# ============================

st.header("🤖 AI Adaptive Response")

user_message = st.text_input("Your message for AI:")

if st.button("Get AI Response"):
    if user_message.strip() == "":
        st.warning("Type a message.")
    else:
        # You can manually pass a blended emotion
        emotion_payload = [
            {"happy": 0.4, "sad": 0.1, "stress": 0.3, "tired": 0.2}
        ]

        res = requests.post(
            f"{API_URL}/llm/respond",
            json={"message": user_message, "emotions": emotion_payload},
        )

        st.subheader("AI Response:")
        st.write(res.json()["reply"])
