"""Load the single allowed credential from a local .env without extra dependencies."""

import os
from pathlib import Path

ENV_PATH = Path(__file__).resolve().parents[1] / ".env"
PLACEHOLDER = "YOUR_GEMINI_API_KEY"


def load_environment(path=None):
    """Environment takes precedence; no interpolation, execution or other variables."""
    existing = os.environ.get("GEMINI_API_KEY", "").strip()
    if existing and existing != PLACEHOLDER:
        return
    path = Path(path) if path is not None else ENV_PATH
    if not path.exists():
        return
    value = None
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].lstrip()
        name, separator, candidate = line.partition("=")
        if separator and name.strip() == "GEMINI_API_KEY":
            candidate = candidate.strip()
            if len(candidate) >= 2 and candidate[0] == candidate[-1] and candidate[0] in "\"'":
                candidate = candidate[1:-1]
            else:
                candidate = candidate.split(" #", 1)[0].rstrip()
            if value is not None:
                raise ValueError("Duplicate credential entry in .env")
            value = candidate
    if value and value != PLACEHOLDER:
        os.environ["GEMINI_API_KEY"] = value
