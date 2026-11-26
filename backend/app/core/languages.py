from fastapi import HTTPException, status
from typing import Optional

class SupportedLanguage:
    def __init__(self, code: str, display_name: str, native_name: str):
        self.code = code
        self.display_name = display_name
        self.native_name = native_name

SUPPORTED_LANGUAGES = {
    "en": SupportedLanguage("en", "English", "English"),
    "hi": SupportedLanguage("hi", "Hindi", "हिन्दी"),
    "bn": SupportedLanguage("bn", "Bengali", "বাংলা"),
    "gu": SupportedLanguage("gu", "Gujarati", "ગુજરાતી"),
    "kn": SupportedLanguage("kn", "Kannada", "ಕನ್ನಡ"),
    "ml": SupportedLanguage("ml", "Malayalam", "മലയാളം"),
    "mr": SupportedLanguage("mr", "Marathi", "मराठी"),
    "pa": SupportedLanguage("pa", "Punjabi", "ਪੰਜਾਬੀ"),
    "ta": SupportedLanguage("ta", "Tamil", "தமிழ்"),
    "te": SupportedLanguage("te", "Telugu", "తెలుగు"),
}

def validate_language_code(code: Optional[str]) -> str:
    """
    Checks if language code is supported, defaulting to English.
    """
    if not code:
        return "en"
    cleaned = code.strip().lower()
    if cleaned not in SUPPORTED_LANGUAGES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Language code '{code}' is not supported. Supported codes: {list(SUPPORTED_LANGUAGES.keys())}"
        )
    return cleaned
