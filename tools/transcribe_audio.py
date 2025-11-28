# tools/transcribe_audio.py

import os
import mimetypes
from typing import Optional

from langchain_core.tools import tool

try:
    # Google GenAI SDK (google-genai)
    from google import genai
    from google.genai import types
except ImportError:
    genai = None
    types = None


def _get_api_key() -> Optional[str]:
    """
    Try a couple of env var names for the Gemini key.
    """
    return (
        os.getenv("GOOGLE_API_KEY")
        or os.getenv("GEMINI_API_KEY")
        or os.getenv("GOOGLE_GENAI_API_KEY")
    )


def _get_client() -> Optional["genai.Client"]:
    """
    Lazily create a Google GenAI client if possible.
    """
    api_key = _get_api_key()
    if not api_key:
        return None

    # You can tweak http_options / vertexai config here if needed.
    return genai.Client(api_key=api_key)


@tool("transcribe_audio")
def transcribe_audio(file_path: str, prompt: Optional[str] = None) -> str:
    """
    Transcribe an audio file at the given local file path using Gemini.

    Args:
        file_path: Absolute or relative path to an audio file
                   previously downloaded by the agent (e.g. via download_file).
        prompt: Optional extra instruction. For quiz tasks, you can pass
                something like: "Extract ONLY the secret code word."

    Returns:
        A transcription string. On error, returns a string starting with
        'TRANSCRIBE_ERROR:' so the agent can detect and react.
    """
    # Basic sanity checks
    if genai is None or types is None:
        return (
            "TRANSCRIBE_ERROR: google-genai is not installed. "
            "Run `pip install google-genai`."
        )

    if not file_path:
        return "TRANSCRIBE_ERROR: file_path is empty."

    if not os.path.exists(file_path):
        return f"TRANSCRIBE_ERROR: file not found: {file_path}"

    api_key = _get_api_key()
    if not api_key:
        return (
            "TRANSCRIBE_ERROR: Missing Gemini API key. "
            "Set GOOGLE_API_KEY or GEMINI_API_KEY in your environment."
        )

    try:
        client = _get_client()
        if client is None:
            return "TRANSCRIBE_ERROR: Failed to initialize Gemini client."
    except Exception as e:
        return f"TRANSCRIBE_ERROR: Error creating Gemini client: {e}"

    # Guess MIME type (mp3/ogg/wav/etc.)
    mime_type, _ = mimetypes.guess_type(file_path)
    if mime_type is None:
        # Safe-ish default; Gemini will usually still handle it
        mime_type = "audio/mpeg"

    # Read audio bytes
    try:
        with open(file_path, "rb") as f:
            audio_bytes = f.read()
    except Exception as e:
        return f"TRANSCRIBE_ERROR: Failed to read audio file: {e}"

    # Prompt for Gemini – tuned for “secret code” style tasks
    base_prompt = (
        "Transcribe this audio clip. "
        "If there is a single secret code word or short phrase, "
        "return ONLY that code (no extra text). "
        "Otherwise, return the full transcript."
    )
    user_prompt = prompt or base_prompt

    try:
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=[
                user_prompt,
                types.Part.from_bytes(
                    data=audio_bytes,
                    mime_type=mime_type,
                ),
            ],
        )
    except Exception as e:
        return f"TRANSCRIBE_ERROR: Gemini API call failed: {e}"

    # Robustly extract text from the response
    text = getattr(response, "text", None)

    if not text and hasattr(response, "candidates"):
        # Fallback extraction if .text is not populated
        try:
            parts = []
            for cand in (response.candidates or []):
                content = getattr(cand, "content", None)
                if not content or not getattr(content, "parts", None):
                    continue
                for part in content.parts:
                    if getattr(part, "text", None):
                        parts.append(part.text)
            if parts:
                text = "\n".join(parts)
        except Exception:
            # we'll handle as "empty" below
            pass

    if not text:
        return "TRANSCRIBE_ERROR: Empty response from Gemini during transcription."

    return text.strip()
