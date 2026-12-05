"""Paramètres du modèle, des corpus et des limites du workflow."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Config:
    """Configuration immuable partagée par le workflow et l'évaluation."""

    data_dir: Path = Path(__file__).parent / "data"
    model_name: str = "Qwen/Qwen2.5-0.5B-Instruct"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    device: str = "auto"
    seed: int = 42
    max_new_tokens: int = 300
    chunk_size: int = 1000
    chunk_overlap: int = 200
    max_calls: int = 40
    max_delegations: int = 6
    max_steps: int = 4
    transmission: str = "faits"


DEFAULT_CONFIG = Config()