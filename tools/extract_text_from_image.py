import os
import base64
from langchain_core.tools import tool
from google import genai

@tool
def extract_text_from_image(image_path: str) -> str:
    """
    Extracts text and describes the content of an image file using Google Gemini Vision
    via the `google-genai` SDK, leveraging the existing `GOOGLE_API_KEY`.

    Args:
        image_path (str): The local file path to the image.

    Returns:
        str: The extracted text and description of the image.
    """
    try:
        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            return "Error: GOOGLE_API_KEY not found in environment variables."

        client = genai.Client(api_key=api_key)

        # Read and encode the image
        with open(image_path, "rb") as image_file:
            image_bytes = image_file.read()
            image_b64 = base64.b64encode(image_bytes).decode("utf-8")

        # Determine media type based on extension
        ext = os.path.splitext(image_path)[1].lower()
        media_type = "image/jpeg"
        if ext == ".png":
            media_type = "image/png"
        elif ext == ".gif":
            media_type = "image/gif"
        elif ext == ".webp":
            media_type = "image/webp"

        prompt_text = (
            "Transcribe all text visible in this image exactly as it appears. "
            "If there are charts or graphs, describe the data points in detail."
        )

        # Upload the image to get a file handle usable by Gemini Vision
        uploaded = client.files.upload(file=image_bytes, mime_type=media_type)
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=[
                uploaded,
                prompt_text,
            ],
        )

        # The SDK returns a response with candidates and text
        if hasattr(response, "text") and response.text:
            return response.text
        # Fallback: try candidates
        if getattr(response, "candidates", None):
            parts = response.candidates[0].content.parts
            # Join text parts if present
            texts = [getattr(p, "text", "") for p in parts if getattr(p, "text", None)]
            if texts:
                return "\n".join(texts)

        # If no text, attempt a stricter OCR prompt retry once
        try:
            strict_prompt = (
                "Return ONLY the exact text visible in the image. "
                "No extra words, no descriptions, preserve punctuation and spacing."
            )
            response2 = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=[
                    uploaded,
                    strict_prompt,
                ],
            )
            if hasattr(response2, "text") and response2.text:
                return response2.text
        except Exception:
            pass

        return "No text extracted from image."

    except Exception as e:
        return f"Error extracting text from image: {str(e)}"
