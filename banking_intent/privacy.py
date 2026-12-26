"""Replace personal data in customer messages before a model sees them."""

import re

# The order matters: an IBAN or a card number also looks like a phone number
PATTERNS = [
    ("EMAIL", r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"),
    ("IBAN", r"\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){2,7}(?: ?[A-Z0-9]{1,3})?\b"
             # In small letters only with digits at the end, or normal words after it would count too
             r"|\b[a-z]{2}\d{2} ?[a-z0-9]{4}(?: ?\d{4}){1,6}(?: ?\d{1,3})?\b"),
    ("CARD", r"\b(?:\d[ -]?){12,18}\d\b"),
    ("PHONE", r"(?<!\w)(?:\+|\(?00?)\d(?:[ ()/.-]{0,3}\d){7,13}\b"),
]


def mask(text):
    for name, pattern in PATTERNS:
        text = re.sub(pattern, "[" + name + "]", text)
    return text
