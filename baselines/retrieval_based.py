"""Baseline 3B: TF-IDF Cosine Retrieval + Fuzzy Matching Baseline (No Neural Model)."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from rapidfuzz import fuzz, process
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.data.clean_data import normalize_for_dedup


class RetrievalAbbreviationBaseline:
    """Retrieve nearest training context per abbreviation using TF-IDF + RapidFuzz."""

    def __init__(self) -> None:
        self.by_abbr: dict[str, list[tuple[str, str]]] = defaultdict(list)
        self.all_entries: list[tuple[str, str, str]] = []
        self.vectorizers: dict[str, TfidfVectorizer] = {}
        self.matrices: dict[str, Any] = {}

    def fit(self, train_records: list[dict[str, Any]]) -> None:
        """Index training records by abbreviation without touching any test set."""
        self.by_abbr.clear()
        self.all_entries.clear()
        for rec in train_records:
            abbr = str(rec["abbreviation"]).strip()
            sent = str(rec["sentence"]).strip()
            exp = str(rec["expected_expansion"]).strip()
            self.by_abbr[abbr.upper()].append((sent, exp))
            self.all_entries.append((abbr, sent, exp))

        self.vectorizers.clear()
        self.matrices.clear()
        for abbr_key, pairs in self.by_abbr.items():
            texts = [normalize_for_dedup(p[0]) for p in pairs]
            if len(pairs) >= 2:
                vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
                mat = vec.fit_transform(texts)
                self.vectorizers[abbr_key] = vec
                self.matrices[abbr_key] = mat

    def predict(self, sentence: str, abbreviation: str) -> str:
        """Return expansion of closest training context for abbreviation."""
        key = abbreviation.strip().upper()
        pairs = self.by_abbr.get(key)
        if pairs:
            if len(pairs) == 1:
                return pairs[0][1]
            vec = self.vectorizers[key]
            mat = self.matrices[key]
            q_vec = vec.transform([normalize_for_dedup(sentence)])
            sims = cosine_similarity(q_vec, mat).ravel()
            best_idx = int(sims.argmax())
            if sims[best_idx] > 0.0:
                return pairs[best_idx][1]
            # Fuzzy string similarity fallback within same abbreviation
            choices = [p[0] for p in pairs]
            match = process.extractOne(sentence, choices, scorer=fuzz.token_sort_ratio)
            if match is not None:
                return pairs[match[2]][1]
            return pairs[0][1]

        # Global fuzzy fallback if abbreviation was never seen in training set
        if not self.all_entries:
            return abbreviation
        all_sents = [e[1] for e in self.all_entries]
        match = process.extractOne(sentence, all_sents, scorer=fuzz.token_sort_ratio)
        if match is not None:
            return self.all_entries[match[2]][2]
        return abbreviation

    def predict_batch(self, items: list[dict[str, Any]]) -> list[str]:
        return [self.predict(item["sentence"], item["abbreviation"]) for item in items]
