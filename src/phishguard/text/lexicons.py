"""Bilingual (EN/FR) social-engineering lexicons.

Phishing works by persuasion: urgency, authority, fear and greed. These lexicons
encode those persuasion principles as phrase lists. They feed two consumers:

1. the **learned model**, as dense count features that generalise across
   corpora better than individual n-grams;
2. the **rule engine**, which turns hits into human-readable evidence.

French phrases are written without accents. Matching happens on accent-stripped text.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import cached_property

from phishguard.text.normalize import strip_accents


@dataclass(frozen=True)
class Lexicon:
    """A named list of phrases compiled into one word-boundary regex."""

    name: str
    phrases: tuple[str, ...]

    @cached_property
    def pattern(self) -> re.Pattern[str]:
        """Compiled alternation, longest phrases first."""
        ordered = sorted(self.phrases, key=len, reverse=True)
        body = "|".join(re.escape(p).replace(r"\ ", r"\s+") for p in ordered)
        return re.compile(rf"(?<!\w)(?:{body})(?!\w)", re.IGNORECASE)

    def find(self, text: str) -> list[str]:
        """Return the matched phrases (lower-cased, whitespace-normalised, in order)."""
        return [
            " ".join(m.group(0).lower().split())
            for m in self.pattern.finditer(strip_accents(text or ""))
        ]

    def count(self, text: str) -> int:
        """Number of matches."""
        return sum(1 for _ in self.pattern.finditer(strip_accents(text or "")))


# Phrase lists are kept compact on purpose; one phrase per line would triple the file.
# fmt: off
URGENCY = Lexicon(
    "urgency",
    (
        "urgent", "urgently", "immediately", "immediate action", "act now", "right away",
        "within 24 hours", "within 48 hours", "final notice", "last warning", "expires today",
        "will expire", "expiring", "limited time", "as soon as possible", "asap", "deadline",
        "time sensitive", "respond now", "don't delay", "do not delay",
        # FR
        "immediatement", "sous 24 heures", "sous 48 heures", "dernier avis", "dernier rappel",
        "action requise", "des que possible", "sans delai", "expire aujourd'hui", "va expirer",
    ),
)

CREDENTIALS = Lexicon(
    "credentials",
    (
        "verify your account", "verify your identity", "confirm your account",
        "confirm your identity", "confirm your password", "update your account",
        "update your information", "update your details", "validate your account",
        "reset your password", "password", "username", "login", "log in", "sign in",
        "security check", "security question", "account verification", "credit card",
        "card number", "cvv", "social security number", "pin code", "bank details",
        "billing information", "one-time password",
        # FR
        "mot de passe", "identifiant", "verifier votre compte", "confirmer votre compte",
        "confirmer vos informations", "mettre a jour vos informations", "carte bancaire",
        "numero de carte", "code de securite", "coordonnees bancaires", "connectez-vous",
    ),
)

FINANCIAL = Lexicon(
    "financial",
    (
        "lottery", "you have won", "winner", "prize", "jackpot", "inheritance", "beneficiary",
        "next of kin", "million dollars", "wire transfer", "western union", "moneygram",
        "bank transfer", "bitcoin", "crypto", "gift card", "refund", "tax refund", "invoice",
        "payment", "outstanding balance", "unclaimed", "investment opportunity", "fund transfer",
        "compensation",
        # FR
        "gagnant", "vous avez gagne", "heritage", "beneficiaire", "virement", "remboursement",
        "facture", "carte cadeau", "paiement", "solde impaye", "indemnisation",
    ),
)

THREAT = Lexicon(
    "threat",
    (
        "account will be closed", "account will be suspended", "account has been suspended",
        "account has been locked", "account is locked", "suspended", "unauthorized",
        "unusual activity", "suspicious activity", "unusual sign-in", "compromised",
        "legal action", "penalty", "terminated", "deactivated", "restricted",
        # FR
        "compte sera ferme", "compte sera suspendu", "compte suspendu", "compte bloque",
        "activite inhabituelle", "activite suspecte", "poursuites", "penalite", "desactive",
    ),
)

VISHING = Lexicon(
    "vishing",
    (
        "press 1", "press one", "call this number", "call us back", "call back", "call us at",
        "call our support", "toll free", "toll-free", "one-time code", "verification code",
        "security code", "otp", "read me the code", "gift cards", "remote access", "anydesk",
        "teamviewer", "stay on the line", "do not hang up", "your social security",
        # FR
        "appuyez sur", "rappelez", "rappelez-nous", "code de verification", "code a usage unique",
        "restez en ligne", "ne raccrochez pas", "conseiller bancaire", "service fraude",
    ),
)

BRANDS = Lexicon(
    "brands",
    (
        "paypal", "apple", "icloud", "microsoft", "office 365", "outlook", "onedrive", "amazon",
        "netflix", "google", "gmail", "facebook", "instagram", "whatsapp", "linkedin", "docusign",
        "dropbox", "dhl", "fedex", "ups", "usps", "irs", "hmrc", "chase", "wells fargo",
        "bank of america", "citibank", "hsbc", "ebay", "coinbase", "binance",
        # FR
        "la poste", "colissimo", "chronopost", "ameli", "impots", "caf", "france travail",
        "societe generale", "bnp paribas", "credit agricole", "la banque postale", "lcl", "orange",
        "free mobile", "sfr", "bouygues",
    ),
)
# fmt: on

SOCIAL_ENGINEERING_LEXICONS = (URGENCY, CREDENTIALS, FINANCIAL, THREAT, VISHING, BRANDS)
