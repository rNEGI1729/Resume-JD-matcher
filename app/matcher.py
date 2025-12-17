import re
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from .embeddings import embed_text
from .skills import SKILL_MAP


STOPWORDS = {
    "the", "and", "in", "of", "to", "with", "for", "on", "a", "an",
    "is", "are", "was", "were", "be", "been", "being",
    "this", "that", "these", "those", "by", "as", "at", "from",
    "or", "it", "its", "we", "you", "your", "our", "their",
    "experience", "work", "working", "ability", "strong", "good"
}


def clean_text(text: str):
    text = text.lower()
    text = re.sub(r"http\\S+", "", text)
    text = re.sub(r"[^a-zA-Z+#. ]", " ", text)
    return text


def extract_phrases(text: str):
    """
    Extract unigrams, bigrams, trigrams
    """
    words = [
        w for w in text.split()
        if w not in STOPWORDS and len(w) > 2
    ]

    phrases = set(words)

    for i in range(len(words) - 1):
        phrases.add(f"{words[i]} {words[i+1]}")

    for i in range(len(words) - 2):
        phrases.add(f"{words[i]} {words[i+1]} {words[i+2]}")

    return phrases


def canonicalize_skills(phrases):
    """
    Map variations → canonical skill names
    """
    canonical = set()

    for canon, variants in SKILL_MAP.items():
        for v in variants:
            if v in phrases:
                canonical.add(canon)

    return canonical


def semantic_match(missing_skills, resume_phrases, threshold=0.75):
    """
    Use embeddings as fallback for semantic similarity
    """
    matched = set()

    if not missing_skills:
        return matched

    resume_emb = embed_text(list(resume_phrases))
    skill_emb = embed_text(list(missing_skills))

    sim = cosine_similarity(skill_emb, resume_emb)

    for i, skill in enumerate(missing_skills):
        if np.max(sim[i]) >= threshold:
            matched.add(skill)

    return matched


def match_resume_jd(resume_text: str, jd_text: str):

    resume_clean = clean_text(resume_text)
    jd_clean = clean_text(jd_text)

    resume_phrases = extract_phrases(resume_clean)
    jd_phrases = extract_phrases(jd_clean)

    resume_skills = canonicalize_skills(resume_phrases)
    jd_skills = canonicalize_skills(jd_phrases)

    exact_matches = resume_skills & jd_skills
    missing = jd_skills - exact_matches

    semantic_matches = semantic_match(missing, resume_phrases)

    final_matched = exact_matches | semantic_matches
    final_missing = jd_skills - final_matched

    if not jd_skills:
        return 0, [], [], "No identifiable skills found."

    score = (len(final_matched) / len(jd_skills)) * 100

    explanation = (
        f"Matched {len(final_matched)} out of {len(jd_skills)} required skills "
        f"using hybrid exact + semantic matching."
    )

    return (
        round(score, 2),
        sorted(final_matched),
        sorted(final_missing),
        explanation
    )
