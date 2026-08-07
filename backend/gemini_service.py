import time

from google import genai
from config import Config

FALLBACK_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-flash-lite-latest",
    "gemini-3.1-flash-lite",
    "gemini-flash-latest",
]
MAX_RETRIES = 3
client = None


def _get_client():
    global client
    Config.validate()
    if client is None:
        client = genai.Client(api_key=Config.GEMINI_API_KEY)
    return client


def _models_to_try() -> list[str]:
    models = [Config.MODEL_NAME]
    for model in FALLBACK_MODELS:
        if model not in models:
            models.append(model)
    return models


def _friendly_error_message(error: Exception) -> str:
    err = str(error)
    if "429" in err or "RESOURCE_EXHAUSTED" in err:
        return (
            "Daily Gemini API quota is used up for your project. "
            "Wait for the reset, enable billing at https://aistudio.google.com/, "
            "or create a new API key from a different Google account."
        )
    if "503" in err or "UNAVAILABLE" in err:
        return "Gemini is temporarily busy. Please try again in a few seconds."
    if "401" in err or "403" in err or "API key" in err:
        return "Invalid Gemini API key. Create a new key at https://aistudio.google.com/apikey"
    return "Sorry, I encountered an error processing your request. Please check your backend logs."


def generate_chat_response(prompt: str) -> str:
    """
    Sends the user prompt to the Gemini API and returns the generated text.
    """
    last_error = None
    try:
        gemini_client = _get_client()
    except ValueError:
        return "Missing Gemini API key. Add GEMINI_API_KEY to your .env file and restart the server."

    for model in _models_to_try():
        for attempt in range(MAX_RETRIES):
            try:
                response = gemini_client.models.generate_content(
                    model=model,
                    contents=prompt,
                )
                return response.text
            except Exception as e:
                last_error = e
                print(f"Error calling Gemini API ({model}, attempt {attempt + 1}): {e}")
                if "503" in str(e) and attempt < MAX_RETRIES - 1:
                    time.sleep(2 ** attempt)
                    continue
                if "429" in str(e) and model != _models_to_try()[-1]:
                    break

    return _friendly_error_message(last_error)
