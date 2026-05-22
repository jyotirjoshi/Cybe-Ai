import mimetypes
import os

def detect_media_type(path_or_filename: str, content_type: str = None) -> str:
    # Try content_type first
    if content_type:
        if content_type.startswith("image"):
            return "image"
        if content_type.startswith("video"):
            return "video"
        if content_type.startswith("audio"):
            return "audio"
        if "text" in content_type or content_type == "application/json":
            return "text"
    # Fallback to extension
    type_guess, _ = mimetypes.guess_type(path_or_filename)
    if type_guess:
        if type_guess.startswith("image"):
            return "image"
        if type_guess.startswith("video"):
            return "video"
        if type_guess.startswith("audio"):
            return "audio"
        if type_guess.startswith("text") or type_guess == "application/json":
            return "text"
    # Documents
    ext = os.path.splitext(path_or_filename)[1].lower()
    if ext in [".pdf", ".docx", ".doc", ".txt"]:
        return "document"
    return "unknown"
