"""Text normalisation and social-engineering lexicons."""

from phishguard.text.lexicons import SOCIAL_ENGINEERING_LEXICONS, Lexicon
from phishguard.text.normalize import normalize_text, strip_accents

__all__ = ["SOCIAL_ENGINEERING_LEXICONS", "Lexicon", "normalize_text", "strip_accents"]
