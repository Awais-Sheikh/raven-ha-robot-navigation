"""
Test script: Confirm Python can talk to Gemini API.
Make sure config.py (with your real API key) is in the same folder.
"""

import google.generativeai as genai
from config import GEMINI_API_KEY

genai.configure(api_key=GEMINI_API_KEY)

model = genai.GenerativeModel('gemini-3.6-flash')

response = model.generate_content("Say 'Hello, connection successful!' and nothing else.")

print(response.text)
