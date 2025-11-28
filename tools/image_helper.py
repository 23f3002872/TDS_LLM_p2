import os
import re
import tempfile
import requests
from urllib.parse import urljoin
from langchain_core.tools import tool

@tool
def find_and_download_image(page_url: str, html: str) -> str:
    """
    Finds the first meaningful image URL in the provided HTML and downloads it locally.
    Returns the local file path to the downloaded image, or an error message string.

    Args:
        page_url (str): The URL of the page the HTML was rendered from (used to resolve relative image paths).
        html (str): The rendered HTML content.

    Returns:
        str: Local path to the downloaded image file, or an error string starting with "Error:".
    """
    try:
        # Heuristic: prefer images likely containing text (png/jpg/jpeg/webp)
        img_candidates = re.findall(r'<img[^>]+src=["\']([^"\']+)["\']', html, flags=re.IGNORECASE)
        if not img_candidates:
            return "Error: No <img> tags found in HTML."

        # Resolve relative URL(s)
        resolved_urls = [urljoin(page_url, u) for u in img_candidates]

        # Prefer common formats that might contain text
        preferred = [u for u in resolved_urls if re.search(r"\.(png|jpg|jpeg|webp|gif)(\?|$)", u, re.IGNORECASE)]
        download_url = preferred[0] if preferred else resolved_urls[0]

        # Download to temporary file
        resp = requests.get(download_url, timeout=20)
        if resp.status_code != 200:
            return f"Error: Failed to download image ({resp.status_code}) from {download_url}"

        ext = ".png"
        m = re.search(r"\.(png|jpg|jpeg|webp|gif)(\?|$)", download_url, re.IGNORECASE)
        if m:
            ext = "." + m.group(1).lower()

        fd, tmp_path = tempfile.mkstemp(suffix=ext)
        os.close(fd)
        with open(tmp_path, "wb") as f:
            f.write(resp.content)
        return tmp_path

    except Exception as e:
        return f"Error: {str(e)}"