"""Évaluation séparée des citations et des faits présents dans une réponse."""

import re

import numpy as np
from pydantic import BaseModel, Field

from config import Config, DEFAULT_CONFIG
from workflow import get_runtime


CITATION = re.compile(r"\[(article|brevet|réf)\s*:\s*([^\]]+)\]")


class Support(BaseModel):
    reason: str = Field(description="Justification en une phrase")
    supported: bool = Field(description="true si le texte source appuie l'affirmation")


class Presence(BaseModel):
    present: bool = Field(description="true si la note contient cette information, même formulée autrement")


def extract_citations(note):
    found = []
    for sentence in re.split(r"(?<=[.!?])\s+(?![^\[]*\])|\n+", note):
        for kind, target in CITATION.findall(sentence):
            claim = re.sub(r"\s+([.,;!?])", r"\1", CITATION.sub("", sentence)).strip()
            found.append((claim, kind, target.strip()))
    return found


def citation_precision(note, config: Config = DEFAULT_CONFIG):
    runtime = get_runtime(config)
    rows = []
    for claim, kind, target in extract_citations(note):
        source = runtime.cited_text(kind, target, claim)
        if source is None:
            rows.append({"phrase": claim, "citation": f"{kind}:{target}", "supported": False, "reason": "source introuvable"})
            continue
        runtime.calls += 1
        verdict = runtime.generate_structured([{"role": "user", "content": (
            f"Texte source :\n{source[:6000]}\n\nAffirmation : {claim}\n\nLe texte source appuie-t-il cette affirmation ?"
        )}], Support, "juge")
        rows.append({"phrase": claim, "citation": f"{kind}:{target}", "supported": verdict.supported, "reason": verdict.reason})
    precision = float(np.mean([row["supported"] for row in rows])) if rows else 0.0
    return precision, rows


def fact_coverage(note, facts, config: Config = DEFAULT_CONFIG):
    runtime = get_runtime(config)
    present = []
    for fact in facts:
        runtime.calls += 1
        result = runtime.generate_structured([{"role": "user", "content": (
            f"Note :\n{note}\n\nInformation : {fact}\n\nLa note contient-elle cette information ?"
        )}], Presence, "juge")
        present.append(result.present)
    return float(np.mean(present)) if present else float("nan")


def score(output, expected, config: Config = DEFAULT_CONFIG):
    """Retourne les métriques de citation et de couverture pour une sortie."""
    citation_score, details = citation_precision(output, config)
    coverage = fact_coverage(output, expected["facts"], config)
    return {
        "citation_precision": citation_score,
        "fact_coverage": coverage,
        "citation_details": details,
    }