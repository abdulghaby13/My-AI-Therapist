import numpy as np
import joblib
import re
import requests
import json
import os
import datetime
from collections import deque
import nltk
import logging

# ⚙ إعدادات أساسية
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# --- أدوات معالجة النصوص ---
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer



stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-z\s]', '', text)
    tokens = text.split()
    tokens = [lemmatizer.lemmatize(w) for w in tokens if w not in stop_words]
    return ' '.join(tokens)

# --- تحميل النموذج ---
sentiment_model_pipeline = None
try:
    model_path = os.path.join("model", "best_emotion_model.joblib")
    sentiment_model_pipeline = joblib.load(model_path)
    logging.info("✅ Sentiment model loaded successfully.")
except FileNotFoundError:
    logging.error(f"❌ خطأ: لم يتم العثور على ملف النموذج في '{model_path}'.")
except Exception as e:
    logging.error(f"❌ خطأ أثناء تحميل النموذج: {e}")

def analyze_sentiment(text):
    if sentiment_model_pipeline is None:
        return "model_not_loaded"

    cleaned_text = clean_text(text)
    if not cleaned_text:
        return "neutral"

    try:
        sentiment = sentiment_model_pipeline.predict([cleaned_text])[0]
        return sentiment
    except Exception as e:
        logging.error(f"❌ خطأ في التنبؤ: {e}")
        return "prediction_error"

# 🔐 استبدل هذا المفتاح بمفتاحك الحقيقي
GEMINI_API_KEY = "AIzaSyB4VX5JsIVi4aPjyVvuWdcQ7Pp5dmP0_XM"
GEMINI_API_URL = "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent"

# --- تتبع المشاعر والأهداف ---
sentiment_log = deque(maxlen=20)
user_goals = []

def log_sentiment_and_message(message, sentiment):
    sentiment_log.append({
        'timestamp': datetime.datetime.now(),
        'message': message,
        'sentiment': sentiment
    })

def get_sentiment_trend():
    if len(sentiment_log) < 5:
        return "Not enough data to analyze."

    sad_count = sum(1 for entry in sentiment_log if entry['sentiment'] == 'sadness')
    joy_count = sum(1 for entry in sentiment_log if entry['sentiment'] == 'joy')

    if sad_count > joy_count * 2:
        return "The user's recent messages indicate a predominantly negative emotional state. Focus on empathy and support."
    if joy_count > sad_count * 2:
        return "The user's recent messages indicate a positive emotional state. You can continue with a positive tone."
    return "The user's recent emotional state is mixed. Proceed with caution and a balanced tone."

def save_user_goal(message):
    goal_text = re.search(r'(هدفي|أريد أن أعمل على|my goal is|i want to work on)(.*)', message, re.I)
    if goal_text and goal_text.group(2).strip():
        user_goals.append(goal_text.group(2).strip())

def get_user_goals():
    return user_goals

# 🚀 دالة توليد الردود باستخدام Gemini API
def generate_response(user_message, chat_history, selected_language="en"):
    if not GEMINI_API_KEY or GEMINI_API_KEY == "YOUR_GEMINI_API_KEY":
        if selected_language == "ar":
            return "أعتذر، مساعد الذكاء الاصطناعي غير مهيأ بشكل صحيح. يرجى التأكد من تعيين مفتاح API.", "error"
        else:
            return "I apologize, the AI assistant is not properly configured. Please make sure the API key is set.", "error"

    emotion = analyze_sentiment(user_message)

    system_instruction_text = ""
    language_instruction_for_gemini = ""

    if selected_language == "ar":
        system_instruction_text = """أنت مساعد نفسي متخصص. مهمتك هي تقديم دعم نفسي متعاطف ومفيد للمرضى.
   يجب أن يكون ردك كطبيب نفسي محترف، اعتمد في ردك على شعور الرسالة وأعطِ كلامًا عاطفيًا يشعرهم بالاهتمام، ويساعدهم على الخروج من حالتهم، وتقديم حلول واقعية رد على الكلمات العادية زى الترحيب او اى حاجة مشابهة بردود مختصرة دون النظر الى المشاعر الخارجة لا تنسى عليك بان تحل مشاكلهم."""
        language_instruction_for_gemini = "أجب باللغة العربية."
    else:
        system_instruction_text = """You are a professional mental health professional. Your mission is to provide compassionate and helpful psychological support to patients. Your response, as a professional mental health professional, should be based on their feelings, offering empathetic responses that make them feel cared for, help them overcome their distress, and offer realistic solutions. Respond to ordinary words, such as greetings or similar, with brief responses, without considering the underlying emotions. Don't forget that you are solving their problems."""
        language_instruction_for_gemini = "Respond in English."

    contents_for_gemini = [{"role": "user", "parts": [{"text": system_instruction_text}]}]

    for item in chat_history:
        contents_for_gemini.append(item)

    contents_for_gemini.append({
        "role": "user",
        "parts": [{
            "text": f"Patient's message: '{user_message}'\nPatient's sentiment: {emotion}\n{language_instruction_for_gemini}\nProvide ONLY the therapeutic response."
        }]
    })

    headers = {"Content-Type": "application/json"}
    payload = {
        "contents": contents_for_gemini,
        "generationConfig": {
            "maxOutputTokens": 150,
            "temperature": 0.7,
            "topP": 0.9,
            "topK": 40
        }
    }

    try:
        response = requests.post(
            f"{GEMINI_API_URL}?key={GEMINI_API_KEY}",
            headers=headers,
            data=json.dumps(payload)
        )
        response.raise_for_status()
        result = response.json()

        if result.get("candidates") and len(result["candidates"]) > 0 and \
           result["candidates"][0].get("content") and \
           result["candidates"][0]["content"].get("parts") and \
           len(result["candidates"][0]["content"]["parts"]) > 0:
            generated_response = result["candidates"][0]["content"]["parts"][0]["text"]
            return generated_response, emotion
        else:
            if selected_language == "ar":
                return "أنا آسف، لم أتمكن من توليد رد في هذه اللحظة. هل يمكنك أن تعيد صياغة سؤالك؟", "unknown"
            else:
                return "I'm sorry, I couldn't generate a response at this moment. Could you rephrase your question?", "unknown"

    except requests.exceptions.RequestException as e:
        logging.error(f"API Request Error: {e}")
        if selected_language == "ar":
            return f"حصل خطأ في الاتصال: {e}. يرجى المحاولة مرة أخرى لاحقًا. 😓", "error"
        else:
            return f"Connection error: {e}. Please try again later. 😓", "error"

    except Exception as e:
        logging.error(f"An unexpected error occurred: {e}")
        if selected_language == "ar":
            return "حصل خطأ أثناء المعالجة، يرجى المحاولة مرة أخرى لاحقًا. 😓", "error"
        else:
            return "An error occurred during processing. Please try again later. 😓", "error"