"""
Core conversation loop: sends the running message history to Google Gemini
with the mode-appropriate system prompt and bound tools.
"""
import os
import sys
import requests

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from agent.prompts import build_system_prompt

MODEL_ENDPOINT_TEMPLATE = (
    "https://generativelanguage.googleapis.com/v1/{model}:generateContent?key={api_key}"
)


class ResearchMatchingAgent:
    def __init__(self, mode: str):
        self.mode = mode

        if not config.GOOGLE_API_KEY or config.GOOGLE_API_KEY.strip().lower().startswith("your_"):
            raise RuntimeError(
                "GOOGLE_API_KEY is not set to a valid key. Update .env with a real Google Gemini API key and restart the app."
            )

        model = config.GOOGLE_MODEL.strip()
        if not model.startswith("models/"):
            model = f"models/{model}"
        self.model = model

        self.api_url = MODEL_ENDPOINT_TEMPLATE.format(
            model=self.model,
            api_key=config.GOOGLE_API_KEY,
        )
        self.system_prompt = build_system_prompt(mode)
        self.history = []  # list of {"role": ..., "content": ...}
        self.pending_confirmation = None

    def send(self, user_text: str) -> str:
        """Sends a user message, drives the tool-use loop, and returns the
        final assistant text to display."""
        self.history.append({"role": "user", "content": user_text})
        return self._send_with_google()

    def _send_with_google(self) -> str:
        prompt_text = self._build_google_prompt()
        try:
            response = requests.post(
                self.api_url,
                json={
                    "model": self.model,
                    "contents": [
                        {
                            "role": "user",
                            "parts": [{"text": prompt_text}],
                        }
                    ],
                    "generationConfig": {
                        "temperature": 0.7,
                        "maxOutputTokens": 1500,
                    },
                },
                timeout=20,
            )
            response.raise_for_status()
            data = response.json()
        except requests.RequestException as e:
            raise RuntimeError(f"Google Gemini request failed: {e}") from e

        text = self._extract_google_text(data)
        self.history.append({"role": "assistant", "content": text})
        return text

    def _build_google_prompt(self) -> str:
        prompt_lines = [self.system_prompt.strip(), ""]
        for message in self.history:
            if message["role"] == "user":
                prompt_lines.append(f"User: {message['content']}")
            elif message["role"] == "assistant":
                prompt_lines.append(f"Assistant: {message['content']}")
        return "\n\n".join(prompt_lines)

    @staticmethod
    def _extract_google_text(response) -> str:
        if isinstance(response, dict):
            candidates = response.get("candidates") or []
            if candidates:
                candidate = candidates[0]
                if isinstance(candidate, dict):
                    output = candidate.get("output")
                    if isinstance(output, str) and output.strip():
                        return output.strip()

                    content = candidate.get("content") or {}
                    if isinstance(content, dict):
                        parts = content.get("parts") or []
                        text_parts = []
                        for part in parts:
                            if isinstance(part, dict) and "text" in part:
                                text_parts.append(str(part["text"]).strip())
                        if text_parts:
                            return "\n".join(text_parts).strip()

                return str(candidate).strip()
        try:
            return str(response["candidates"][0]["output"]).strip()
        except Exception:
            return str(response)

    @staticmethod
    def _extract_text(content_blocks) -> str:
        parts = [b.text for b in content_blocks if getattr(b, "type", None) == "text"]
        return "\n".join(parts).strip() or "(no response text)"

    @staticmethod
    def _stringify(result) -> str:
        import json

        try:
            return json.dumps(result, ensure_ascii=False, default=str)
        except Exception:
            return str(result)
