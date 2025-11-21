import cv2
from mediapipe.python.solutions import face_mesh
import numpy as np
import tempfile

def analyze_face(image_bytes):
    # Save temp image
    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
        tmp.write(image_bytes)
        tmp.flush()
        img = cv2.imread(tmp.name)

    if img is None:
        return {"error": "Invalid image"}

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    with face_mesh.FaceMesh(
        static_image_mode=True,
        max_num_faces=1
    ) as fm:

        results = fm.process(img_rgb)

        if not results.multi_face_landmarks:
            return {"face_detected": False}

        # TEMP simple placeholder emotion scores
        return {
            "happy": float(np.random.uniform(0.4, 0.8)),
            "sad": float(np.random.uniform(0.1, 0.4)),
            "stress": float(np.random.uniform(0.2, 0.7)),
            "tired": float(np.random.uniform(0.3, 0.8))
        }
