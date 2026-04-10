"""
ingest.py — Load and preprocess text logs from various sources.

Supported input types:
  - Plain .txt files (one entry per line)
  - .csv files (must have a 'text' column; optionally a 'timestamp' column)
  - .jsonl files (each line: {"text": "...", "timestamp": "..."})
  - Direct string list (for programmatic use)

Usage:
    from ingest import load_logs
    entries = load_logs("my_journal.txt")
    entries = load_logs("logs.csv")
    entries = load_logs(["Today was great.", "Feeling anxious about the deadline."])
"""

import re
import json
import csv
from pathlib import Path
from datetime import datetime, timezone


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def load_logs(source) -> list[dict]:
    """
    Load text logs from a file path or a list of strings.

    Returns a list of dicts:
        [{"text": str, "timestamp": datetime, "source": str}, ...]
    """
    if isinstance(source, list):
        return _from_list(source)

    path = Path(source)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {source}")

    ext = path.suffix.lower()
    if ext == ".txt":
        return _from_txt(path)
    elif ext == ".csv":
        return _from_csv(path)
    elif ext in (".jsonl", ".json"):
        return _from_jsonl(path)
    else:
        raise ValueError(f"Unsupported file type: {ext}. Use .txt, .csv, or .jsonl")


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------

def _from_list(entries: list) -> list[dict]:
    now = datetime.now(timezone.utc)
    return [
        {"text": clean(str(e)), "timestamp": now, "source": "direct"}
        for e in entries if str(e).strip()
    ]


def _from_txt(path: Path) -> list[dict]:
    results = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            # Try to parse leading timestamp like "2024-01-15: text"
            ts, text = _parse_timestamp_prefix(line)
            results.append({"text": clean(text), "timestamp": ts, "source": path.name})
    return results


def _from_csv(path: Path) -> list[dict]:
    results = []
    with open(path, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            text = row.get("text") or row.get("content") or row.get("entry")
            if not text or not text.strip():
                continue
            ts_raw = row.get("timestamp") or row.get("date") or row.get("created_at")
            ts = _parse_datetime(ts_raw)
            results.append({"text": clean(text), "timestamp": ts, "source": path.name})
    return results


def _from_jsonl(path: Path) -> list[dict]:
    results = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            text = obj.get("text") or obj.get("content") or obj.get("entry", "")
            if not text.strip():
                continue
            ts = _parse_datetime(obj.get("timestamp") or obj.get("date"))
            results.append({"text": clean(text), "timestamp": ts, "source": path.name})
    return results


# ---------------------------------------------------------------------------
# Text cleaning
# ---------------------------------------------------------------------------

def clean(text: str) -> str:
    """
    Normalize a raw text entry:
      - Strip leading/trailing whitespace
      - Collapse multiple spaces/newlines
      - Remove URLs
      - Decode common HTML entities
    """
    text = text.strip()
    text = re.sub(r"https?://\S+", "", text)           # strip URLs
    text = re.sub(r"&amp;", "&", text)
    text = re.sub(r"&lt;", "<", text)
    text = re.sub(r"&gt;", ">", text)
    text = re.sub(r"&quot;", '"', text)
    text = re.sub(r"\s+", " ", text)                   # collapse whitespace
    return text.strip()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _parse_timestamp_prefix(line: str) -> tuple[datetime, str]:
    """Try to extract a date from the start of a line, e.g. '2024-01-15: ...'"""
    pattern = r"^(\d{4}-\d{2}-\d{2})[:\s]+"
    m = re.match(pattern, line)
    if m:
        try:
            ts = datetime.strptime(m.group(1), "%Y-%m-%d").replace(tzinfo=timezone.utc)
            return ts, line[m.end():]
        except ValueError:
            pass
    return datetime.now(timezone.utc), line


def _parse_datetime(value) -> datetime:
    if not value:
        return datetime.now(timezone.utc)
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    for fmt in ("%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d", "%d/%m/%Y"):
        try:
            return datetime.strptime(str(value).strip(), fmt).replace(tzinfo=timezone.utc)
        except ValueError:
            continue
    return datetime.now(timezone.utc)


# ---------------------------------------------------------------------------
# Quick test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    samples = [
        "2024-01-10: Had a really productive day, feeling great!",
        "Woke up exhausted. Everything feels heavy and slow.",
        "Team meeting went well. A little nervous about the presentation tomorrow.",
        "Can't stop thinking about all the things that could go wrong.",
        "Great workout, good coffee, good vibes.",
    ]
    entries = load_logs(samples)
    for e in entries:
        print(f"[{e['timestamp'].date()}] {e['text'][:60]}")
