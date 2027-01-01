"""Settings, read from environment variables or a `.env` file in the project folder."""
from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load_env_file(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = (part.strip() for part in line.split("=", 1))
            if value and not os.environ.get(key):
                os.environ[key] = value


_load_env_file(ROOT / ".env")


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


@dataclass
class Settings:
    app_name: str = "EvidenceLoom"          # shown in the page and in exported reports
    # The language model runs locally in llama.cpp. Its files are kept outside the project
    # folder because they are too large to sync.
    llm_url: str = field(default_factory=lambda: _env("LLM_URL", "http://127.0.0.1:8080"))
    llm_file: str = field(default_factory=lambda: _env("LLM_FILE", "Qwen3-4B-Q4_K_M.gguf"))
    llm_threads: int = field(default_factory=lambda: int(_env("LLM_THREADS", "4")))
    llm_timeout: float = field(default_factory=lambda: float(_env("LLM_TIMEOUT", "1200")))
    models_dir: Path = field(default_factory=lambda: Path(
        _env("MODELS_DIR", str(Path.home() / "research-platform-models"))))

    embedding_model: str = field(
        default_factory=lambda: _env("EMBEDDING_MODEL", "sentence-transformers/all-mpnet-base-v2"))
    nli_model: str = field(default_factory=lambda: _env("NLI_MODEL", "roberta-large-mnli"))

    quick: bool = False                 # see quick_settings below
    search_deadline: float = 60         # seconds; providers that take longer are left out
    search_enough: float = 60           # after this long, go on as soon as there are 10 sources to read
    max_subquestions: int = 3           # the question itself plus up to two more
    results_per_provider: int = 4
    sentences_embedded_per_source: int = 30
    sentences_per_source: int = 3       # most relevant sentences read from each source
    paper_claims_per_subquestion: int = 5      # places kept for journal and conference papers
    max_claims_per_subquestion: int = 14
    table_claims_per_subquestion: int = 4       # table rows and figure captions, on top of the sentences
    papers_opened_for_tables: int = 3   # open-access papers whose tables are read; none in quick mode
    max_rounds: int = 2                 # first retrieval plus at most one follow-up

    relevance_threshold: float = 0.40   # sentence vs. sub-question cosine
    similarity_threshold: float = 0.60  # candidate pair cosine, before NLI
    nli_threshold: float = 0.70         # probability needed for a link
    side_threshold: float = 0.80        # probability needed to say that a claim answers a yes-or-no question with yes or no
    max_pairs_per_subquestion: int = 40
    min_claims: int = 3                 # fewer claims than this is a gap
    support_threshold: float = 0.50     # entailment needed for a cited sentence to count as supported

    # For the ablation in the paper: parts that are switched off, out of "planning", "contradictions", "recitation" and
    # "rewriting". verify_first makes Quick mode verify the claims before it writes, which the reader has to wait for.
    without: tuple[str, ...] = ()
    verify_first: bool = False

    cache_dir: Path = ROOT / "data" / "http_cache"
    runs_dir: Path = ROOT / "data" / "runs"
    data_dir: Path = ROOT / "data"


def quick_settings(settings: Settings) -> Settings:
    """One search on the question itself, less text per source, and one short model call.

    Verification and citation checks still run, on fewer claims.
    """
    return replace(settings, quick=True, search_deadline=12, search_enough=7, results_per_provider=5, max_rounds=1,
                   sentences_embedded_per_source=5, sentences_per_source=2, max_claims_per_subquestion=12,
                   max_pairs_per_subquestion=7, table_claims_per_subquestion=3, papers_opened_for_tables=0)
