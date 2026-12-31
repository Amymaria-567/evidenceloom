"""Download the three public test sets. Run: python -m evaluation.get_datasets

SciFact:  Wadden et al., 2020, Allen Institute for AI, listed as CC BY-NC 2.0.
PubMedQA: Jin et al., 2019, MIT licence.
BoolQ:    Clark et al., 2019, CC BY-SA 3.0.
"""
import hashlib
import io
import tarfile
from pathlib import Path

import requests

HERE = Path(__file__).parent / "datasets"
SCIFACT = "https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz"
PUBMEDQA = "https://raw.githubusercontent.com/pubmedqa/pubmedqa/master/data/ori_pqal.json"

BOOLQ = "https://huggingface.co/datasets/google/boolq/resolve/main/data/validation-00000-of-00001.parquet"


def fetch(url: str) -> bytes:
    r = requests.get(url, timeout=120)
    r.raise_for_status()
    print(url, len(r.content), "bytes, sha256", hashlib.sha256(r.content).hexdigest())
    return r.content


def main() -> None:
    (HERE / "scifact").mkdir(parents=True, exist_ok=True)
    (HERE / "pubmedqa").mkdir(parents=True, exist_ok=True)
    if not (HERE / "scifact" / "data").exists():
        with tarfile.open(fileobj=io.BytesIO(fetch(SCIFACT)), mode="r:gz") as tar:
            tar.extractall(HERE / "scifact", filter="data")
    if not (HERE / "pubmedqa" / "ori_pqal.json").exists():
        (HERE / "pubmedqa" / "ori_pqal.json").write_bytes(fetch(PUBMEDQA))
    (HERE / "boolq").mkdir(exist_ok=True)
    if not (HERE / "boolq" / "validation.parquet").exists():
        (HERE / "boolq" / "validation.parquet").write_bytes(fetch(BOOLQ))


if __name__ == "__main__":
    main()
