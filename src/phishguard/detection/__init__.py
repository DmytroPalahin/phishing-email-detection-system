"""Rule-based, explainable phishing indicators."""

from phishguard.detection.indicators import RULES, detect_indicators, rule_verdict

__all__ = ["RULES", "detect_indicators", "rule_verdict"]
