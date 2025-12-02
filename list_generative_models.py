# list_generative_models.py
from dotenv import load_dotenv
import os
import google.generativeai as genai

load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
if not GEMINI_API_KEY:
    raise SystemExit("Set GEMINI_API_KEY in your .env and re-run this script.")

genai.configure(api_key=GEMINI_API_KEY)

# try to call list_models (works in recent google.generativeai versions)
try:
    models = genai.list_models()  # returns list-like of model dicts or objects
    print("Available models (raw):\n")
    for m in models:
        print(m)
except Exception as e:
    # fallback: print helpful error if list_models not available
    print("Could not call genai.list_models(); error:", e)
    print("If 'list_models' is not present in this SDK version, try upgrading the 'google-generativeai' package.")
