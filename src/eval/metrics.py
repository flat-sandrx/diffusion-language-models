"""External scores. Each published metric is loaded from Hugging Face evaluate."""

from __future__ import annotations

import math
from collections import Counter
from contextlib import contextmanager

import evaluate
import torch

# dataset, causal scorer, and MAUVE featurizer for each language preset.
# --dataset, --scorer, and --mauve-model override these.
PRESETS = {
    "en": {
        "dataset": "roneneldan/TinyStories",
        "scorer": "openai-community/gpt2-large",
        "mauve_model": "gpt2-large",
        "trust_remote_code": False,
        "bertscore_lang": "en",
    },
    "fr": {
        "dataset": "MaxLSB/LeCarnet",
        "scorer": "lightonai/pagnol-large",
        "mauve_model": "camembert-base",
        "trust_remote_code": True,
        "bertscore_lang": "fr",
    },
}


class Metrics:
    """Score continuation and infill records under one language preset."""

    BERTSCORE_MODEL = "xlm-roberta-base"

    def __init__(self, scorer: str, mauve_model: str, *, trust_remote_code: bool, lang: str):
        self.scorer = scorer
        self.mauve_model = mauve_model
        self.trust_remote_code = trust_remote_code
        self.lang = lang

    @classmethod
    def from_preset(cls, preset: dict) -> Metrics:
        return cls(
            preset["scorer"],
            preset["mauve_model"],
            trust_remote_code=preset["trust_remote_code"],
            lang=preset["bertscore_lang"],
        )

    def score_generate(self, rows: list[dict]) -> dict:
        """Generative perplexity, diversity, and MAUVE for continuation records."""
        predictions, references = self.pairs(rows, "prediction", "reference")
        sequences = [row["prediction_ids"] for row in rows if row.get("prediction_ids")]
        return {
            "task": "generate",
            "n": len(rows),
            "scorer": self.scorer,
            "mauve_model": self.mauve_model,
            "gen_perplexity": self.perplexity(predictions),
            "unigram_entropy": self.unigram_entropy(sequences),
            "distinct_2": self.distinct_2(sequences),
            "mauve": self.mauve(predictions, references),
            "tokens_per_sec": self.tokens_per_sec(rows),
        }

    def score_infill(self, rows: list[dict]) -> dict:
        """chrF and BERTScore on the span, and external perplexity of the full document."""
        predictions, references = self.pairs(rows, "prediction", "reference")
        documents = [row["document"] for row in rows if str(row.get("document", "")).strip()]
        if not documents:
            raise ValueError("no completed documents to score")
        return {
            "task": "infill",
            "n": len(rows),
            "n_restricted": sum(bool(row.get("restricted")) for row in rows),
            "scorer": self.scorer,
            "bertscore_model": self.BERTSCORE_MODEL,
            "chrf": self.chrf(predictions, references),
            "bertscore_f1": self.bertscore(predictions, references),
            "doc_perplexity": self.perplexity(documents),
            "tokens_per_sec": self.tokens_per_sec(rows),
        }

    @staticmethod
    def tokens_per_sec(rows: list[dict]) -> float | None:
        """Mean generated tokens per second per sequence. None when samples were not timed."""
        if any(row.get("seconds") is None for row in rows):
            return None
        rates = []
        for row in rows:
            seconds = float(row["seconds"])
            if seconds <= 0:
                return None
            rates.append(len(row.get("prediction_ids") or []) / seconds)
        return sum(rates) / len(rates)

    def perplexity(self, texts: list[str]) -> float:
        """Mean perplexity of ``texts`` under the frozen causal LM."""
        metric = evaluate.load("perplexity")
        with self.trusted_loaders():
            result = metric.compute(predictions=texts, model_id=self.scorer, device=self.device)
        return float(result["mean_perplexity"])

    def mauve(self, predictions: list[str], references: list[str]) -> float:
        metric = evaluate.load("mauve")
        device_id = 0 if torch.cuda.is_available() else -1
        result = metric.compute(
            predictions=predictions,
            references=references,
            featurize_model_name=self.mauve_model,
            device_id=device_id,
            max_text_length=256,
        )
        score = result.mauve if hasattr(result, "mauve") else result["mauve"]
        return float(score)

    def chrf(self, predictions: list[str], references: list[str]) -> float:
        metric = evaluate.load("chrf")
        result = metric.compute(predictions=predictions, references=references)
        return float(result["score"])

    def bertscore(self, predictions: list[str], references: list[str]) -> float:
        metric = evaluate.load("bertscore")
        result = metric.compute(
            predictions=predictions,
            references=references,
            model_type=self.BERTSCORE_MODEL,
            lang=self.lang,
        )
        scores = result["f1"]
        return float(sum(scores) / len(scores))

    @staticmethod
    def unigram_entropy(sequences: list[list[int]]) -> float:
        """Bits of unigram entropy over continuation token ids."""
        counts = Counter(token for seq in sequences for token in seq)
        total = sum(counts.values())
        if total == 0:
            return 0.0
        return -sum((n / total) * math.log2(n / total) for n in counts.values())

    @staticmethod
    def distinct_2(sequences: list[list[int]]) -> float:
        """Fraction of unique bigrams among continuation token ids."""
        bigrams = [pair for seq in sequences for pair in zip(seq, seq[1:])]
        if not bigrams:
            return 0.0
        return len(set(bigrams)) / len(bigrams)

    @staticmethod
    def pairs(rows: list[dict], prediction: str, reference: str) -> tuple[list[str], list[str]]:
        pairs = [
            (row[prediction], row[reference])
            for row in rows
            if str(row[prediction]).strip() and str(row[reference]).strip()
        ]
        if not pairs:
            raise ValueError("no non-empty prediction/reference pairs to score")
        preds, refs = zip(*pairs)
        return list(preds), list(refs)

    @property
    def device(self) -> str:
        return "cuda" if torch.cuda.is_available() else "cpu"

    @contextmanager
    def trusted_loaders(self):
        """evaluate's perplexity metric does not forward trust_remote_code."""
        import transformers

        causal = transformers.AutoModelForCausalLM.from_pretrained
        tokenizers = transformers.AutoTokenizer.from_pretrained

        def load_causal(*args, **kwargs):
            kwargs.setdefault("trust_remote_code", self.trust_remote_code)
            return causal(*args, **kwargs)

        def load_tokenizer(*args, **kwargs):
            kwargs.setdefault("trust_remote_code", self.trust_remote_code)
            tokenizer = tokenizers(*args, **kwargs)
            if not hasattr(tokenizer, "special_tokens_map_extended"):
                tokenizer.special_tokens_map_extended = tokenizer.special_tokens_map
            return tokenizer

        transformers.AutoModelForCausalLM.from_pretrained = load_causal
        transformers.AutoTokenizer.from_pretrained = load_tokenizer
        try:
            yield
        finally:
            transformers.AutoModelForCausalLM.from_pretrained = causal
            transformers.AutoTokenizer.from_pretrained = tokenizers
