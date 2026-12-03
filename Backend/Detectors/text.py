import re
import statistics

def score_text(text: str) -> float:
    """Returns 0 to 1. Higher means more AI-like (by this crude measure)."""
    sentences = [s for s in re.split(r"[.!?]+", text) if s.strip()]
    words = re.findall(r"\b\w+\b", text.lower())

    if len(sentences) < 3 or len(words) < 50:
        return 0.5  # not enough text to judge

    lengths = [len(s.split()) for s in sentences]
    # Burstiness: humans vary sentence length more than AI tends to
    burstiness = statistics.pstdev(lengths) / (statistics.mean(lengths) or 1)
    # Vocabulary variety
    variety = len(set(words)) / len(words)

    score = 0.5 * (1 - min(burstiness, 1)) + 0.5 * (1 - min(variety, 1))
    return round(min(max(score, 0.0), 1.0), 3)