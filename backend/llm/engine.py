from transformers import pipeline

chat = pipeline("text-generation", model="gpt2")

def get_llm_response(emotion, msg):
    tone = "supportive"
    if emotion["stress"] > 0.6:
        tone = "calm and concise"
    if emotion["sad"] > 0.6:
        tone = "empathetic"
    if emotion["happy"] > 0.6:
        tone = "positive and energetic"

    prompt = f"""
User message: {msg}
Emotion: {emotion}
Respond in a {tone} tone with helpful advice.
"""

    result = chat(prompt, max_length=120, num_return_sequences=1)[0]['generated_text']
    return result
