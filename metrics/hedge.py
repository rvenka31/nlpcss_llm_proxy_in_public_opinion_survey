"""
This file contains the hedge analysis logic for the metrics computation.
"""
from __future__ import annotations
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Set, Tuple
import pandas as pd
import spacy


@dataclass
class HedgeMatcher:
    nlp: Any  # spacy.Language
    lemmatized_hedge_terms: Set[str]
    phrase_hedge_terms: List[List[str]]

    @classmethod
    def from_csv(cls, hedge_csv: Path) -> "HedgeMatcher":
        """Load hedging terms from CSV and prepare lemmatized versions using spaCy."""

        # Load spaCy model with minimal components for performance
        try:
            nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])
        except OSError:
            print("Downloading spaCy model en_core_web_sm...")
            subprocess.run(["python", "-m", "spacy", "download", "en_core_web_sm"], check=True)
            nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])

        df = pd.read_csv(hedge_csv)
        if df.empty:
            raise ValueError(f"No hedge terms found in {hedge_csv}")

        col = df.columns[0]
        terms_raw = [str(v).strip().lower() for v in df[col].dropna().tolist()]
        terms = sorted({t for t in terms_raw if t})

        single_terms = [t for t in terms if " " not in t]
        phrase_terms_raw = [t for t in terms if " " in t]

        # Batch lemmatize all single-word terms in one pass
        lemmatized_single_terms: Set[str] = set()
        for doc in nlp.pipe(single_terms, batch_size=256):
            if doc:
                lemmatized_single_terms.add(doc[0].lemma_)

        # Batch lemmatize all multi-word phrases in one pass
        phrase_terms: List[List[str]] = []
        for doc in nlp.pipe(phrase_terms_raw, batch_size=256):
            lemmatized_phrase = [token.lemma_ for token in doc if token.is_alpha or "'" in token.text]
            if lemmatized_phrase:
                phrase_terms.append(lemmatized_phrase)

        return cls(
            nlp=nlp,
            lemmatized_hedge_terms=lemmatized_single_terms,
            phrase_hedge_terms=phrase_terms
        )

    def _match_doc(self, doc) -> Tuple[bool, int, int, List[Tuple[str, str]]]:
        """Core matching logic on an already-processed spaCy Doc."""
        tokens = [token for token in doc if token.is_alpha or "'" in token.text]
        total_tokens = len(tokens)
        if total_tokens == 0:
            return False, 0, 0, []

        lemmatized_tokens = [token.lemma_ for token in tokens]
        hedge_count = 0
        matched_tokens: List[Tuple[str, str]] = []
        matched_positions: Set[int] = set()

        # Phrases first to prevent double-counting
        for phrase in self.phrase_hedge_terms:
            phrase_len = len(phrase)
            for i in range(len(lemmatized_tokens) - phrase_len + 1):
                if lemmatized_tokens[i:i + phrase_len] == phrase:
                    matched_positions.update(range(i, i + phrase_len))
                    for j in range(i, i + phrase_len):
                        matched_tokens.append((tokens[j].text, lemmatized_tokens[j]))
                    hedge_count += 1

        for i, lemma in enumerate(lemmatized_tokens):
            if i not in matched_positions and lemma in self.lemmatized_hedge_terms:
                matched_tokens.append((tokens[i].text, lemma))
                hedge_count += 1

        return hedge_count > 0, hedge_count, total_tokens, matched_tokens

    def analyze(self, text: str) -> Tuple[bool, int, int, List[Tuple[str, str]]]:
        """Analyze a single text for hedging."""
        if not isinstance(text, str):
            return False, 0, 0, []
        return self._match_doc(self.nlp(text.lower()))

    def analyze_batch(self, texts: List) -> List[Tuple[bool, int, int, List[Tuple[str, str]]]]:
        """Analyze a list of texts using nlp.pipe() for batch efficiency."""
        placeholder = (False, 0, 0, [])
        results = [placeholder] * len(texts)
        valid = [(i, t.lower()) for i, t in enumerate(texts) if isinstance(t, str) and t.strip()]
        if not valid:
            return results
        indices, lowered = zip(*valid)
        for i, doc in zip(indices, self.nlp.pipe(lowered, batch_size=256)):
            results[i] = self._match_doc(doc)
        return results


def summarize_hedging(run_df: pd.DataFrame) -> pd.DataFrame:
    """Compute hedging stats for overall, dimension, question, and run."""
    results = []

    # Define groups to aggregate
    groups = [
        ("overall", lambda d: d.assign(group="overall")[["group"]]),
        ("dimension", lambda d: d[["dimension"]].rename(columns={"dimension": "group"})),
        ("question", lambda d: d[["question"]].rename(columns={"question": "group"})),
        ("run", lambda d: d["run_id"].apply(lambda r: f"run_{r}").to_frame(name="group")),
    ]

    for g_type, grouper_func in groups:
        grouped = run_df.groupby(grouper_func(run_df)["group"])
        agg = grouped.agg(
            responses=("has_hedge", "count"),
            responses_with_hedge=("has_hedge", "sum"),
            hedge_matches=("hedge_matches", "sum"),
            total_tokens=("total_tokens", "sum")
        ).reset_index()

        agg["group_type"] = g_type
        agg["pct_responses_with_hedge"] = (agg["responses_with_hedge"] / agg["responses"]) * 100.0
        agg["pct_tokens_hedge"] = (agg["hedge_matches"] / agg["total_tokens"]) * 100.0
        results.append(agg)

    out = pd.concat(results, ignore_index=True)
    out = out[["group_type", "group", "responses", "responses_with_hedge", "pct_responses_with_hedge", "hedge_matches", "total_tokens", "pct_tokens_hedge"]]
    return out


def export_hedge_validation_csv(run_df: pd.DataFrame, out_dir: Path) -> None:
    """
    Export detailed hedge validation CSV with actual matched tokens.
    One row per response that contains hedging.
    """
    # Filter to only responses with hedging
    hedged = run_df[run_df["has_hedge"] == True].copy()

    if hedged.empty:
        print("     No hedged responses found; skipping hedge validation export.")
        return

    # Select columns for validation
    validation_cols = [
        "row_idx", "question", "dimension", "run_id",
        "matched_hedge_original", "matched_hedge_lemmatized",
        "hedge_matches", "total_tokens"
    ]

    validation_df = hedged[validation_cols].sort_values(["row_idx", "question", "run_id"]).reset_index(drop=True)

    # Export to CSV
    out_path = out_dir / "hedge_validation_detail.csv"
    validation_df.to_csv(out_path, index=False)
    print(f"     Exported {len(validation_df)} hedged responses to {out_path.name}")
