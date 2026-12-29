"""Approach 1: keyword rules (English and Hinglish)."""
import re

THEME_WORDS = {
    "late_delivery": r"late|delay|still waiting|der se|took \d+|\d+ ?min",
    "cold_food": r"cold|thanda|not hot",
    "wrong_item": r"missing|wrong|never ordered|instead|ordered .* got|got only|galat",
    "rude_staff": r"rude|shout|yell|misbehav|abus|badtameez",
    "price": r"price|pricey|expensive|charges?|fees?|mehenga|mahanga|costly|rs \d+",
    "app_issue": r"app (crash|is so slow|shows|hang)|crash|otp|payment|coupon|refund not|error \d+|login",
}
NEGATIVE = r"bad|worst|pathetic|disappoint|bakwas|uninstall|never|ridiculous|😡|👎|😞|🤡"
POSITIVE = r"love|great|amazing|superb|tasty|fresh|recommend|good|accha|thanks|🔥|😋"
MILD = r"chalega|but ok|\bok\b|\bfine\b|thoda"


def rule_theme(text: str) -> str:
    """The theme complained about first; 'other' if nothing matches."""
    low = text.lower()
    hits = {t: m.start() for t, p in THEME_WORDS.items() if (m := re.search(p, low))}
    return min(hits, key=hits.get) if hits else "other"


def rule_sentiment(text: str) -> str:
    low = text.lower()
    if re.search(NEGATIVE, low):
        return "negative"
    if re.search(MILD, low):
        return "neutral"
    if rule_theme(text) != "other":
        return "negative"
    return "positive" if re.search(POSITIVE, low) else "neutral"


def classify_with_rules(texts: list[str]) -> list[dict]:
    return [{"theme": rule_theme(t), "sentiment": rule_sentiment(t)} for t in texts]
