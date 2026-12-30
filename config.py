"""API settings are read from environment variables. Never commit real keys."""
import os

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_API_KEYS = [k for k in os.getenv("GEMINI_API_KEYS", GEMINI_API_KEY).split(",") if k]
OPENROUTER_MODEL = "google/gemini-3.6-flash"
