"""
Central configuration for the Research Matching Chatbot.
Loads all settings from environment variables (see .env.example).
"""
import os
from dotenv import load_dotenv

load_dotenv()

# --- Gemini / Google LLM ---
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "AIzaSyBPw5d8ReICZtJCbB80oeYrtWcJXR1WvSc")
GOOGLE_MODEL = os.getenv("GOOGLE_MODEL", "gemini-2.5-flash")

# --- Web search / trends ---
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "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")

# --- Semantic Scholar ---
SEMANTIC_SCHOLAR_API_KEY = os.getenv("SEMANTIC_SCHOLAR_API_KEY", "")
SEMANTIC_SCHOLAR_BASE_URL = "https://api.semanticscholar.org/graph/v1"

# --- Email ---
SMTP_HOST = os.getenv("SMTP_HOST", "smtp.gmail.com")
SMTP_PORT = int(os.getenv("SMTP_PORT", "587"))
SMTP_USERNAME = os.getenv("SMTP_USERNAME", "")
SMTP_PASSWORD = os.getenv("SMTP_PASSWORD", "")
SMTP_FROM_NAME = os.getenv("SMTP_FROM_NAME", "Research Matching Assistant")

# --- Paths ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FACULTY_DATA_DIR = os.path.join(BASE_DIR, "faculty_data")
CHROMA_PERSIST_DIR = os.path.join(BASE_DIR, "db", "chroma_store")
CHROMA_COLLECTION_NAME = "faculty_profiles"

# --- Behavior ---
DEFAULT_MATCH_TOP_K = 3


def missing_keys_report():
    """Returns a human-readable list of missing/optional keys, for a friendly startup warning."""
    warnings = []
    if not GOOGLE_API_KEY:
        warnings.append("GOOGLE_API_KEY is not set - the agent cannot think/respond without it.")
    if not TAVILY_API_KEY:
        warnings.append("TAVILY_API_KEY is not set - Professor Mode trend analysis will be unavailable.")
    if not SMTP_USERNAME or not SMTP_PASSWORD:
        warnings.append("SMTP credentials are not set - send_summary_email will run in DRY-RUN mode only.")
    return warnings
