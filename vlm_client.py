"""
Shared Gemini client with automatic API-key rotation.
When one key hits a rate-limit / quota error (HTTP 429), it
automatically switches to the next key in config.GEMINI_API_KEYS
and retries — until it succeeds or every key has been tried.
"""

import time
import google.generativeai as genai
from config import GEMINI_API_KEYS

MODEL_NAME = 'gemini-3.6-flash'

# error text jo batata hai "ye key ka quota khatam ho gaya"
QUOTA_ERROR_KEYWORDS = ["429", "quota", "rate limit", "resource_exhausted", "resourceexhausted"]


class GeminiKeyPool:
    def __init__(self, api_keys):
        if not api_keys:
            raise ValueError("GEMINI_API_KEYS config.py mein khali hai")
        self.api_keys = api_keys
        self.current_index = 0
        self.exhausted_keys = set()
        self._configure_current()

    def _configure_current(self):
        key = self.api_keys[self.current_index]
        genai.configure(api_key=key)
        self.model = genai.GenerativeModel(MODEL_NAME)
        print(f"    [VLM] Using API key #{self.current_index + 1}/{len(self.api_keys)}")

    def _switch_to_next_key(self):
        self.exhausted_keys.add(self.current_index)
        if len(self.exhausted_keys) >= len(self.api_keys):
            return False  # sari keys khatam ho gayin
        self.current_index = (self.current_index + 1) % len(self.api_keys)
        while self.current_index in self.exhausted_keys:
            self.current_index = (self.current_index + 1) % len(self.api_keys)
        self._configure_current()
        return True

    def generate(self, prompt, image):
        """
        Current key try karta hai. Agar quota/rate-limit error aaye to
        agli key pe switch karke phir try karta hai — jab tak koi key
        kaam kar jaye ya sab khatam ho jayein.
        Returns (response, latency) ya (None, None) agar sab keys fail ho gayin.
        """
        attempts = len(self.api_keys)

        for _ in range(attempts):
            try:
                t0 = time.time()
                response = self.model.generate_content([prompt, image])
                latency = time.time() - t0
                return response, latency
            except Exception as e:
                error_text = str(e).lower()
                is_quota_issue = any(kw in error_text for kw in QUOTA_ERROR_KEYWORDS)

                if is_quota_issue:
                    print(f"    [VLM] Key #{self.current_index + 1} exhausted ({e}). Rotating...")
                    switched = self._switch_to_next_key()
                    if not switched:
                        print("    [VLM] All API keys exhausted for this call.")
                        return None, None
                    continue  # nayi key ke sath phir try karo
                else:
                    print(f"    [VLM call failed: {e}]")
                    return None, None

        return None, None


# Ek hi shared instance jo dono scripts import karengi
vlm_pool = GeminiKeyPool(GEMINI_API_KEYS)
