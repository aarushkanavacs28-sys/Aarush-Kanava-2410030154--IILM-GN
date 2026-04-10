# Mood Detection in Daily Text Logs

A modular Python project for detecting emotions/moods in any kind of daily text log — journals, standup notes, chat messages, etc.

---

## Project structure

```
mood_detection/
├── ingest.py        — Load & clean text from .txt / .csv / .jsonl / raw strings
├── classifier.py    — Classify mood using VADER or a HuggingFace transformer
├── storage.py       — Persist results to SQLite; query & aggregate
├── dashboard.py     — Streamlit dashboard with charts, heatmap, word clouds
└── requirements.txt — All dependencies
```

---

## Setup

```bash
# 1. Create a virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the dashboard
streamlit run dashboard.py
```

The first run will download the HuggingFace model (~300 MB). Subsequent runs load it from cache.

---

## Quick programmatic usage

```python
from ingest import load_logs
from classifier import MoodClassifier
from storage import MoodStore

# 1. Load your logs (any format)
entries = load_logs("my_journal.txt")
# or: entries = load_logs(["Had a great day!", "Feeling anxious."])
# or: entries = load_logs("logs.csv")   # needs a 'text' column

# 2. Classify
clf = MoodClassifier(backend="transformer")   # or "vader" for speed
results = clf.predict_batch(entries)

# 3. Inspect
for r in results:
    print(f"{r['emoji']} {r['label']} ({r['confidence']:.0%}) — {r['text'][:60]}")

# 4. Store
store = MoodStore("mood_logs.db")
store.save(results)

# 5. Analyse
print(store.daily_stats())
print(store.label_distribution())
store.export_csv("export.csv")
```

---

## Input formats

### .txt — one entry per line
```
2024-01-15: Had a great day at work!
Feeling tired but satisfied.
```

### .csv — must have a `text` column
```csv
timestamp,text
2024-01-15,Had a great day at work!
2024-01-16,Feeling tired but satisfied.
```

### .jsonl — one JSON object per line
```jsonl
{"timestamp": "2024-01-15", "text": "Had a great day at work!"}
{"timestamp": "2024-01-16", "text": "Feeling tired but satisfied."}
```

---

## Backends

| Backend | Labels | Speed | Accuracy | GPU needed |
|---|---|---|---|---|
| `vader` | positive / negative / neutral | Very fast | Moderate | No |
| `transformer` | joy / sadness / anger / fear / disgust / surprise / neutral | Slower | High | Optional |

Swap backends at any time — they share the same interface.

---

## Extending the project

- **Add your own model**: change `model_name` in `MoodClassifier.__init__` to any HuggingFace text-classification model.
- **Multi-language**: swap in `nlptown/bert-base-multilingual-uncased-sentiment` or similar.
- **Alerts**: the dashboard already detects negative mood streaks ≥ 3 days; extend `_negative_streak()` for custom logic.
- **API**: wrap `ingest + classifier + storage` in a FastAPI route for real-time ingestion from other apps.
- **Scheduled ingestion**: add a simple cron job or APScheduler task that reads a log file on a timer and calls `store.save()`.
