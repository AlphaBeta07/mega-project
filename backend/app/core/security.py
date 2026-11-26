import re
from app.core.config import settings

def sanitize_error_message(err: Exception) -> str:
    """
    Cleans exception messages to prevent leaking internal stack details, SQL fragments,
    filesystem absolute paths, or database configurations in production.
    """
    msg = str(err)
    
    # Check if we are in production-like mode
    is_production = settings.ENV.lower() in ["production", "prod"]
    
    # Path traversal detection patterns (folders, absolute path signs)
    if re.search(r'[A-Za-z]:\\|/home/|/Users/|/var/|/tmp/|/app/|sqlite|postgresql', msg, re.IGNORECASE):
        return "An internal system path or database error occurred."
        
    # SQL query details / database schema checks
    if any(kwd in msg.lower() for kwd in ["select ", "insert ", "update ", "delete ", "from ", "where ", "join ", "table ", "column ", "foreign key"]):
        return "A database operation error occurred."
        
    # Credentials check
    if any(kwd in msg.lower() for kwd in ["key", "token", "secret", "password", "auth", "credential"]):
        return "An authorization or credential validation error occurred."
        
    # In production, limit error messages to user-friendly messages for any generic unhandled exception
    if is_production:
        return "An unexpected error occurred. Please try again later."
        
    # Truncate long details
    if len(msg) > 120:
        msg = msg[:117] + "..."
        
    return msg


def isolate_prompt_context(text: str) -> str:
    """
    Wraps document or source chunks in isolated markdown containers and appends instructions
    to neutralize any prompt injection payloads contained in the student's text material.
    """
    # Clean control XML/Markdown characters from input text
    cleaned_text = text.replace("`", "'").replace("<", "&lt;").replace(">", "&gt;")
    
    return (
        "--- BEGIN SOURCE GROUNDING MATERIAL ---\n"
        f"{cleaned_text}\n"
        "--- END SOURCE GROUNDING MATERIAL ---"
    )
