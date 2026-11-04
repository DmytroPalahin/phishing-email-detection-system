"""Deterministic synthetic emails for tests, CI and the 60-second demo.

**Never report metrics on this data.** It is template-generated and trivially
separable. It exists so the whole system (training, artifact, API, CLI) can be
exercised end-to-end without downloading any third-party corpus.
"""

from __future__ import annotations

import random

import pandas as pd

from phishguard.datasets.corpora import content_key

_NAMES = ["Alice", "Bob", "Claire", "David", "Emma", "Farid", "Ines", "Julien", "Karim", "Léa"]
_COMPANIES = ["acme.com", "globex.io", "initech.fr", "umbrella.org", "contoso.com"]
_BRANDS = ["PayPal", "Microsoft 365", "Amazon", "Netflix", "DHL", "Apple", "La Poste", "Ameli"]
_BAD_HOSTS = [
    "secure-login.verify-account.xyz", "198.51.100.23", "bit.ly/3xYz9", "paypa1-support.top",
    "xn--pypal-4ve.com", "account-update.click", "login.microsoftonline.security-check.ml",
]  # fmt: skip

_PHISHING = [
    (
        "Urgent: verify your {brand} account",
        "Dear customer,\nWe detected unusual activity on your {brand} account. Your account "
        "will be suspended within 24 hours unless you verify your identity.\n"
        "Log in here: http://{host}/login\nThank you,\n{brand} Security Team",
    ),
    (
        "Your package could not be delivered",
        "Hello,\nYour parcel is waiting. A delivery fee of $2.99 is required. Confirm your "
        "card number and billing information at http://{host}/pay immediately.\n{brand}",
    ),
    (
        "You have won a prize!",
        "Congratulations {name}! You are the lucky winner of $1,000,000 in our annual lottery. "
        "To claim your prize send your bank details and a wire transfer fee to {name}@{host}.",
    ),
    (
        "Invoice #{num} overdue - final notice",
        "Your subscription renewal of $499.99 was charged. If you did not authorize this "
        "payment call our support immediately at +1 (888) 555-{num4} to cancel and get a refund.",
    ),
    (
        "Password expires today",
        "Your mailbox password expires today. Act now to keep your account: "
        "https://{host}/owa/reset?user={name}. Failure to do so will lock your account.",
    ),
    (
        "Confidentiel: virement urgent",
        "Bonjour {name},\nJ'ai besoin que vous effectuiez un virement urgent aujourd'hui pour "
        "un dossier confidentiel. Merci de confirmer vos informations sur http://{host}/sg "
        "sans délai.\nCordialement, le Directeur",
    ),
    (
        "Votre compte {brand} est suspendu",
        "Madame, Monsieur,\nNous avons détecté une activité inhabituelle. Votre compte sera "
        "suspendu sous 24 heures. Mettez à jour vos informations et votre mot de passe ici : "
        "http://{host}/fr/connexion",
    ),
]

_LEGIT = [
    (
        "Meeting notes - {topic}",
        "Hi {name},\nThanks for joining today's {topic} sync. Action items: finalize the "
        "roadmap, review the budget, and schedule the next session for Thursday.\nBest,\n{name2}",
    ),
    (
        "Re: {topic} pull request",
        "Looks good to me. I left two small comments on the tests. Once CI is green feel free "
        "to merge. The docs are at https://docs.{company}/{topic}.",
    ),
    (
        "Your order has shipped",
        "Hi {name}, your order #{num} has shipped and should arrive on Monday. You can view "
        "your order history in your account on https://www.{company}/orders.",
    ),
    (
        "Team lunch on Friday",
        "Hello everyone,\nWe are organizing a team lunch on Friday at noon to celebrate the "
        "{topic} release. Please reply by Wednesday if you can join.\n{name2}",
    ),
    (
        "Weekly newsletter: {topic}",
        "This week in {topic}: new features, a community spotlight and upcoming events. "
        "Read more on our blog at https://blog.{company}/weekly.",
    ),
    (
        "Compte rendu de la réunion {topic}",
        "Bonjour {name},\nVoici le compte rendu de notre réunion sur {topic}. Prochaine étape : "
        "valider le planning avec l'équipe jeudi.\nBonne journée,\n{name2}",
    ),
]
_TOPICS = ["data platform", "migration", "Q3 planning", "onboarding", "search", "MLOps"]


def generate_synthetic_corpus(n: int = 400, *, seed: int = 0) -> pd.DataFrame:
    """Generate ``n`` balanced synthetic emails in the canonical dataset schema."""
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        is_phish = i % 2 == 0
        subject_t, body_t = rng.choice(_PHISHING if is_phish else _LEGIT)
        fields = {
            "brand": rng.choice(_BRANDS),
            "host": rng.choice(_BAD_HOSTS),
            "name": rng.choice(_NAMES),
            "name2": rng.choice(_NAMES),
            "topic": rng.choice(_TOPICS),
            "company": rng.choice(_COMPANIES),
            "num": rng.randint(10_000, 99_999),
            "num4": rng.randint(1_000, 9_999),
        }
        subject, body = subject_t.format(**fields), body_t.format(**fields)
        body += f"\n\n-- ref {rng.randint(0, 10**9)}"
        domain = rng.choice(_BAD_HOSTS if is_phish else _COMPANIES).split("/")[0]
        rows.append(
            {
                "id": content_key(subject, body),
                "source": "synthetic_phish" if is_phish else "synthetic_legit",
                "label": int(is_phish),
                "subject": subject,
                "body": body,
                "sender": f"{fields['name']} <{fields['name'].lower()}@{domain}>",
                "receiver": "you@example.com",
                "date": "",
            }
        )
    return pd.DataFrame(rows)
