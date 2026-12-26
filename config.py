
import os
from pathlib import Path
from dotenv import load_dotenv

from google import genai
from google.genai import types

BASE_DIR = Path(__file__).resolve().parent

load_dotenv(BASE_DIR / ".env")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if not GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY is missing.")

retry_options = types.HttpRetryOptions(
    attempts=4,
    initial_delay=2.0,
    max_delay=15.0,
    http_status_codes=[503, 500, 502, 504, 429]
)

client = genai.Client(
    api_key=GEMINI_API_KEY,
    http_options=types.HttpOptions(
        timeout=12000,
        retry_options=retry_options
    )
)

print("Gemini client initialized successfully.")
