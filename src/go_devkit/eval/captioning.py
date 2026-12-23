"""Off-road vision-language caption evaluation (smoothed sentence BLEU, ROUGE-L, Token-F1, Terrain Grounding)."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

from go_devkit.ontology import Ontology

_TOKEN_RE = re.compile(r"[a-z0-9]+")

# Synonym map grounded in GO ontology classes (avoiding overly ambiguous weather words)
_CONCEPT_SYNONYMS: dict[str, tuple[str, ...]] = {
    "dirt": ("dirt", "soil", "trail", "dirt path", "dirt road", "earth"),
    "grass": ("grass", "grassy", "meadow", "field", "lawn", "turf"),
    "trees": ("tree", "trees", "forest", "woodland", "woods", "canopy", "trunks"),
    "pole": ("pole", "poles", "utility pole", "post", "posts"),
    "water": ("water", "pond", "stream", "creek", "river", "lake"),
    "sky": ("sky", "clouds", "cloudy", "overcast"),
    "vehicle": ("vehicle", "car", "truck", "atv", "ugv", "tractor", "trailer"),
    "object": ("object", "equipment", "sign", "box", "container", "drum", "barrel"),
    "asphalt": ("asphalt", "paved", "pavement", "tarmac"),
    "building": ("building", "garage", "barn", "shed", "house", "structure"),
    "log": ("log", "logs", "fallen tree", "fallen branch", "timber"),
    "person": ("person", "people", "human", "pedestrian", "man", "woman"),
    "fence": ("fence", "fencing", "gate", "barbed wire"),
    "bush": ("bush", "bushes", "shrub", "shrubs", "brush", "foliage", "vegetation"),
    "concrete": ("concrete", "sidewalk", "curb", "slab"),
    "barrier": ("barrier", "barricade", "cone", "guardrail", "bollard"),
    "puddle": ("puddle", "puddles", "standing water"),
    "mud": ("mud", "muddy", "slush"),
    "rubble": ("rubble", "debris", "rocks", "rocky", "boulders", "stones"),
    "mulch": ("mulch", "woodchips", "dead leaves"),
    "gravel": ("gravel", "pebbles", "crushed stone"),
    "snow": ("snow", "snowy", "snow-covered", "icy", "ice"),
}


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def _ngrams(tokens: list[str], n: int) -> Counter[tuple[str, ...]]:
    return Counter(tuple(tokens[i : i + n]) for i in range(max(0, len(tokens) - n + 1)))


def sentence_bleu(pred: str, ref: str, max_n: int = 4) -> float:
    """Smoothed sentence BLEU-N (add-0.1 smoothing for n > 1, effective order capped by sentence length)."""
    p_toks = _tokenize(pred)
    r_toks = _tokenize(ref)
    if not p_toks or not r_toks:
        return 0.0
    bp = 1.0 if len(p_toks) > len(r_toks) else math.exp(1.0 - len(r_toks) / len(p_toks))
    eff_max_n = max(1, min(int(max_n), len(p_toks), len(r_toks)))
    log_prec = 0.0
    for n in range(1, eff_max_n + 1):
        p_ng = _ngrams(p_toks, n)
        r_ng = _ngrams(r_toks, n)
        total = sum(p_ng.values())
        clipped = sum(min(cnt, r_ng[g]) for g, cnt in p_ng.items())
        eps = 0.1 if n > 1 else 0.0
        prec = (clipped + eps) / (total + eps) if (total + eps) > 0 else 0.0
        log_prec += math.log(max(prec, 1e-12)) / eff_max_n
    return float(bp * math.exp(log_prec))


def token_f1(pred: str, ref: str) -> float:
    """Bag-of-words multiset Token F1."""
    p = Counter(_tokenize(pred))
    r = Counter(_tokenize(ref))
    if not p or not r:
        return 0.0
    overlap = sum((p & r).values())
    if overlap == 0:
        return 0.0
    prec = overlap / sum(p.values())
    rec = overlap / sum(r.values())
    return float(2.0 * prec * rec / (prec + rec))


def rouge_l_f1(pred: str, ref: str) -> float:
    """ROUGE-L F1 score based on Longest Common Subsequence."""
    p = _tokenize(pred)
    r = _tokenize(ref)
    if not p or not r:
        return 0.0
    m, n = len(p), len(r)
    prev = [0] * (n + 1)
    for i in range(1, m + 1):
        curr = [0] * (n + 1)
        pi = p[i - 1]
        for j in range(1, n + 1):
            if pi == r[j - 1]:
                curr[j] = prev[j - 1] + 1
            else:
                curr[j] = max(prev[j], curr[j - 1])
        prev = curr
    lcs = prev[n]
    if lcs == 0:
        return 0.0
    prec = lcs / m
    rec = lcs / n
    return float(2.0 * prec * rec / (prec + rec))


def extract_terrain_concepts(text: str) -> set[str]:
    """Extract GO ontology terrain/obstacle concepts mentioned in a caption."""
    low = text.lower()
    toks = set(_tokenize(low))
    present: set[str] = set()
    for concept, synonyms in _CONCEPT_SYNONYMS.items():
        for syn in synonyms:
            if " " in syn or "-" in syn:
                if syn in low:
                    present.add(concept)
                    break
            elif syn in toks:
                present.add(concept)
                break
    return present


def evaluate_captions(
    predictions: dict[str, str],
    references: dict[str, str],
    *,
    caption_type: str = "short",
    strict: bool = True,
) -> dict[str, Any]:
    """Evaluate predicted captions against ground-truth references keyed by sample_id.

    When `strict=True`, requires predictions for 100% of reference IDs.
    """
    ctype = caption_type.lower()
    if ctype not in ("short", "long"):
        raise ValueError(f"caption_type must be 'short' or 'long', got '{caption_type}'.")
    _ = Ontology.load()

    if not references:
        raise ValueError("Reference captions dict is empty.")

    missing = sorted(set(references.keys()) - set(predictions.keys()))
    extra = sorted(set(predictions.keys()) - set(references.keys()))
    if strict and missing:
        raise ValueError(
            f"Incomplete caption submission: {len(missing)}/{len(references)} reference IDs "
            f"missing predictions (e.g. {missing[:5]}). Pass `strict=False` for partial eval."
        )

    matched_ids = sorted(set(predictions.keys()) & set(references.keys()))
    if not matched_ids:
        raise ValueError("No overlapping sample IDs between predictions and references.")

    b1_list: list[float] = []
    b4_list: list[float] = []
    rl_list: list[float] = []
    tf1_list: list[float] = []
    concept_tp = 0
    concept_fp = 0
    concept_fn = 0

    for sid in matched_ids:
        pred = str(predictions[sid])
        ref = str(references[sid])
        b1_list.append(sentence_bleu(pred, ref, max_n=1))
        b4_list.append(sentence_bleu(pred, ref, max_n=4))
        rl_list.append(rouge_l_f1(pred, ref))
        tf1_list.append(token_f1(pred, ref))

        p_concepts = extract_terrain_concepts(pred)
        r_concepts = extract_terrain_concepts(ref)
        concept_tp += len(p_concepts & r_concepts)
        concept_fp += len(p_concepts - r_concepts)
        concept_fn += len(r_concepts - p_concepts)

    c_prec = concept_tp / max(concept_tp + concept_fp, 1)
    c_rec = concept_tp / max(concept_tp + concept_fn, 1)
    c_f1 = (2.0 * c_prec * c_rec / (c_prec + c_rec)) if (c_prec + c_rec) > 0 else 0.0

    return {
        "task": "captioning",
        "caption_type": ctype,
        "strict": strict,
        "submittable": bool(strict and len(missing) == 0),
        "matched_samples": len(matched_ids),
        "total_reference_samples": len(references),
        "missing_predictions": len(missing),
        "extra_predictions": len(extra),
        "metrics": {
            "sentence_BLEU-1": round(float(sum(b1_list) / len(b1_list)), 6),
            "sentence_BLEU-4": round(float(sum(b4_list) / len(b4_list)), 6),
            "ROUGE-L": round(float(sum(rl_list) / len(rl_list)), 6),
            "Token-F1": round(float(sum(tf1_list) / len(tf1_list)), 6),
            "terrain_concept_precision": round(float(c_prec), 6),
            "terrain_concept_recall": round(float(c_rec), 6),
            "terrain_concept_f1": round(float(c_f1), 6),
        },
    }
