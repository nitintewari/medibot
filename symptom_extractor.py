"""
symptom_extractor.py
---------------------
Nitin Tewari | MediBot - RAG Medical Chatbot
--------------------------------------------
This module adds spaCy-based Named Entity Recognition (NER)
on top of the base RAG pipeline from AIwithhassan/medical-chatbot.

What it does:
  1. Extracts symptoms/medical entities from user queries using spaCy
  2. Enriches the query before passing it to the FAISS retriever
  3. Returns structured symptom data alongside the LLM response

Usage:
  from symptom_extractor import SymptomExtractor
  extractor = SymptomExtractor()
  result = extractor.process_query("I have a severe headache and high fever")
"""

import spacy
from spacy.matcher import PhraseMatcher
from typing import Tuple
import re

# ── Load spaCy model ──────────────────────────────────────────────────────────
# Run: python -m spacy download en_core_web_md
try:
    nlp = spacy.load("en_core_web_md")
except OSError:
    raise OSError(
        "spaCy model not found. Run: python -m spacy download en_core_web_md"
    )

# ── Medical symptom vocabulary ─────────────────────────────────────────────────
# Curated list of common symptoms — extend as needed
SYMPTOM_TERMS = [
    # Pain-related
    "headache", "migraine", "chest pain", "abdominal pain", "back pain",
    "joint pain", "muscle pain", "sore throat", "ear pain", "neck pain",

    # Respiratory
    "cough", "shortness of breath", "wheezing", "runny nose", "nasal congestion",
    "sneezing", "difficulty breathing",

    # Fever & temperature
    "fever", "high fever", "chills", "night sweats", "low grade fever",

    # Gastrointestinal
    "nausea", "vomiting", "diarrhea", "constipation", "bloating",
    "heartburn", "indigestion", "loss of appetite",

    # Neurological
    "dizziness", "fainting", "confusion", "memory loss", "numbness",
    "tingling", "seizure", "blurred vision",

    # Skin
    "rash", "itching", "swelling", "bruising", "hives", "jaundice",

    # General
    "fatigue", "weakness", "weight loss", "weight gain", "insomnia",
    "anxiety", "depression", "dehydration",
]

# ── Severity modifiers ─────────────────────────────────────────────────────────
SEVERITY_MODIFIERS = {
    "high":    ["severe", "extreme", "intense", "unbearable", "worst", "acute", "high"],
    "medium":  ["moderate", "mild", "occasional", "intermittent", "recurring"],
    "low":     ["slight", "minor", "little", "barely", "light"],
}

# Flatten to a lookup dict: word -> level
SEVERITY_LOOKUP = {
    word: level
    for level, words in SEVERITY_MODIFIERS.items()
    for word in words
}

# Duration keywords
DURATION_PATTERN = re.compile(
    r"\b(\d+\s*(?:hour|hours|day|days|week|weeks|month|months)|since\s+\w+|for\s+\w+)\b",
    re.IGNORECASE,
)


class SymptomExtractor:
    """
    Extracts structured medical entities from free-text user queries.

    Attributes:
        nlp         : spaCy language model
        matcher     : PhraseMatcher for symptom terms
    """

    def __init__(self):
        self.nlp = nlp
        self.matcher = PhraseMatcher(nlp.vocab, attr="LOWER")

        # Add symptom terms to matcher
        patterns = [nlp.make_doc(term) for term in SYMPTOM_TERMS]
        self.matcher.add("SYMPTOM", patterns)

    # ── Core extraction ────────────────────────────────────────────────────────

    def extract_symptoms(self, text: str) -> list[dict]:
        """
        Extract symptoms with severity and context window from text.

        Returns:
            List of dicts: [{symptom, severity, context}, ...]
        """
        doc = self.nlp(text)
        matches = self.matcher(doc)
        extracted = []
        seen = set()

        for match_id, start, end in matches:
            symptom = doc[start:end].text.lower()

            if symptom in seen:
                continue
            seen.add(symptom)

            # Context window: 3 tokens before symptom
            context_start = max(0, start - 3)
            context_tokens = [t.text.lower() for t in doc[context_start:start]]

            # Detect severity from surrounding tokens
            severity = "unknown"
            for token in context_tokens:
                if token in SEVERITY_LOOKUP:
                    severity = SEVERITY_LOOKUP[token]
                    break

            extracted.append({
                "symptom":  symptom,
                "severity": severity,
                "context":  doc[context_start:end + 2].text,
            })

        return extracted

    def extract_duration(self, text: str) -> str | None:
        """Extract duration mentions like '3 days', 'since Monday'."""
        match = DURATION_PATTERN.search(text)
        return match.group(0) if match else None

    def extract_negations(self, text: str) -> list[str]:
        """
        Detect negated symptoms using dependency parsing.
        E.g. 'no fever' → fever is negated, exclude from results.
        """
        doc = self.nlp(text)
        negated = []
        for token in doc:
            if token.dep_ == "neg":
                # Get the head word and surrounding tokens
                head = token.head
                negated.append(head.text.lower())
        return negated

    # ── Query enrichment ───────────────────────────────────────────────────────

    def enrich_query(self, original_query: str) -> Tuple[str, dict]:
        """
        Main method — enrich the user's query with extracted medical entities.

        Args:
            original_query: Raw user input string

        Returns:
            enriched_query : Augmented query string for FAISS retrieval
            metadata       : Structured dict of extracted entities
        """
        symptoms   = self.extract_symptoms(original_query)
        duration   = self.extract_duration(original_query)
        negations  = self.extract_negations(original_query)

        # Filter out negated symptoms
        negated_terms = set(negations)
        symptoms = [s for s in symptoms if s["symptom"] not in negated_terms]

        # Build enriched query
        symptom_terms = [s["symptom"] for s in symptoms]
        enriched_parts = [original_query]

        if symptom_terms:
            enriched_parts.append(
                f"Symptoms identified: {', '.join(symptom_terms)}."
            )
        if duration:
            enriched_parts.append(f"Duration: {duration}.")

        enriched_query = " ".join(enriched_parts)

        metadata = {
            "original_query":  original_query,
            "symptoms":        symptoms,
            "duration":        duration,
            "negated_symptoms": list(negated_terms),
            "symptom_count":   len(symptoms),
        }

        return enriched_query, metadata

    def format_for_display(self, metadata: dict) -> str:
        """
        Format extracted metadata into a human-readable sidebar summary.
        Used in medibot.py Streamlit sidebar.
        """
        lines = ["### 🩺 Detected Medical Entities\n"]

        if not metadata["symptoms"]:
            lines.append("_No specific symptoms detected._")
        else:
            lines.append(f"**Symptoms Found:** {metadata['symptom_count']}\n")
            for s in metadata["symptoms"]:
                severity_emoji = {"high": "🔴", "medium": "🟡", "low": "🟢"}.get(
                    s["severity"], "⚪"
                )
                lines.append(
                    f"- {severity_emoji} **{s['symptom'].title()}** "
                    f"_(severity: {s['severity']})_"
                )

        if metadata["duration"]:
            lines.append(f"\n**Duration:** {metadata['duration']}")

        if metadata["negated_symptoms"]:
            lines.append(
                f"\n**Negated (excluded):** {', '.join(metadata['negated_symptoms'])}"
            )

        return "\n".join(lines)


# ── Quick test ─────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    extractor = SymptomExtractor()

    test_queries = [
        "I have a severe headache and high fever for 3 days",
        "I feel nausea but no vomiting, slight dizziness since Monday",
        "My chest pain is unbearable and I have shortness of breath",
        "I'm experiencing fatigue and mild back pain occasionally",
    ]

    for query in test_queries:
        print(f"\n{'='*60}")
        print(f"Query: {query}")
        enriched, meta = extractor.enrich_query(query)
        print(f"Enriched: {enriched}")
        print(f"Symptoms: {meta['symptoms']}")
        print(f"Duration: {meta['duration']}")
        print(f"Negated:  {meta['negated_symptoms']}")
