import os
import base64
import requests
from google import genai

# Reuse the same API key as the rest of the project
client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])

def image_ocr(image_url: str) -> str:
    """
    Download an image from image_url and extract any text from it
    using Gemini Vision. Returns the extracted text as a string.
    """
    resp = requests.get(image_url, timeout=30)
    resp.raise_for_status()
    image_bytes = resp.content

    # Gemini expects inline_data with base64
    inline_data = {
        "mime_type": "image/png",  # or image/jpeg if needed
        "data": base64.b64encode(image_bytes).decode("ascii"),
    }

    prompt = (
        "Read the text in this image and return ONLY the exact secret code, "
        "without extra words, quotes, or punctuation."
    )

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=[
            {
                "role": "user",
                "parts": [
                    {"text": prompt},
                    {"inline_data": inline_data},
                ],
            }
        ],
    )

    return (response.text or "").strip()
