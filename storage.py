"""
storage.py — SQLite persistence layer for mood log entries.

Schema
------
  entries
    id          INTEGER PRIMARY KEY
    text        TEXT
    timestamp   TEXT (ISO-8601)
    source      TEXT
    label       TEXT
    confidence  REAL
    scores      TEXT (JSON blob)
    emoji       TEXT
    color       TEXT
    created_at  TEXT

Usage
-----
    from storage import MoodStore

    store = MoodStore("mood_logs.db")
    store.save(entries)                         # list of enriched dicts
    df = store.load_all()                       # pandas DataFrame
    df = store.load_range("2024-01-01", "2024-03-31")
    stats = store.daily_stats()                 # daily aggregates
    store.clear()                               # wipe all data
"""

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


DB_SCHEMA = """
CREATE TABLE IF NOT EXISTS entries (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    text        TEXT    NOT NULL,
    timestamp   TEXT    NOT NULL,
    source      TEXT    DEFAULT 'unknown',
    label       TEXT    NOT NULL,
    confidence  REAL    NOT NULL,
    scores      TEXT    NOT NULL,
    emoji       TEXT,
    color       TEXT,
    created_at  TEXT    NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_timestamp ON entries (timestamp);
CREATE INDEX IF NOT EXISTS idx_label     ON entries (label);
"""


class MoodStore:
    """
    Thin wrapper around an SQLite database for storing mood entries.

    Parameters
    ----------
    db_path : str | Path
        Path to the SQLite database file. Created if it doesn't exist.
    """

    def __init__(self, db_path: str | Path = "mood_logs.db"):
        self.db_path = Path(db_path)
        self._init_db()

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------

    def save(self, entries: list[dict]) -> int:
        """
        Persist a list of enriched entry dicts.
        Returns the number of rows inserted.
        """
        rows = [self._to_row(e) for e in entries if e.get("label")]
        if not rows:
            return 0
        with self._conn() as conn:
            conn.executemany(
                """INSERT INTO entries
                   (text, timestamp, source, label, confidence, scores, emoji, color, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                rows,
            )
        return len(rows)

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------

    def load_all(self) -> pd.DataFrame:
        """Return all entries as a DataFrame."""
        return self._query("SELECT * FROM entries ORDER BY timestamp ASC")

    def load_range(self, start: str, end: str) -> pd.DataFrame:
        """
        Return entries between two dates (inclusive).
        Dates as 'YYYY-MM-DD' strings.
        """
        return self._query(
            "SELECT * FROM entries WHERE timestamp >= ? AND timestamp <= ? ORDER BY timestamp ASC",
            (start, end + "T23:59:59"),
        )

    def load_by_label(self, label: str) -> pd.DataFrame:
        return self._query(
            "SELECT * FROM entries WHERE label = ? ORDER BY timestamp ASC",
            (label,),
        )

    def daily_stats(self) -> pd.DataFrame:
        """
        Aggregate entries by calendar day.

        Columns:
            date         — YYYY-MM-DD
            count        — number of entries
            top_mood     — most frequent mood that day
            avg_conf     — mean confidence
            mood_scores  — mean score per label (JSON)
        """
        df = self.load_all()
        if df.empty:
            return pd.DataFrame()

        df["date"] = pd.to_datetime(df["timestamp"]).dt.date.astype(str)

        # Decode scores JSON
        df["scores"] = df["scores"].apply(json.loads)

        # Expand score keys into columns
        score_cols = pd.json_normalize(df["scores"])
        score_cols.index = df.index

        daily = (
            df.groupby("date")
            .agg(
                count=("label", "count"),
                top_mood=("label", lambda x: x.value_counts().idxmax()),
                avg_conf=("confidence", "mean"),
            )
            .reset_index()
        )

        # Mean score per label per day
        score_df = pd.concat([df[["date"]], score_cols], axis=1)
        mean_scores = score_df.groupby("date").mean().round(4)
        mean_scores.columns = [f"score_{c}" for c in mean_scores.columns]
        mean_scores = mean_scores.reset_index()

        daily = daily.merge(mean_scores, on="date", how="left")
        daily["avg_conf"] = daily["avg_conf"].round(4)
        return daily

    def label_distribution(self) -> pd.Series:
        """Return value counts for each mood label."""
        df = self.load_all()
        if df.empty:
            return pd.Series(dtype=int)
        return df["label"].value_counts()

    def count(self) -> int:
        with self._conn() as conn:
            return conn.execute("SELECT COUNT(*) FROM entries").fetchone()[0]

    # ------------------------------------------------------------------
    # Maintenance
    # ------------------------------------------------------------------

    def clear(self):
        """Delete all entries. Useful for resetting during development."""
        with self._conn() as conn:
            conn.execute("DELETE FROM entries")
        print("Database cleared.")

    def export_csv(self, path: str | Path = "mood_export.csv"):
        """Export all entries to a CSV file."""
        df = self.load_all()
        df.to_csv(path, index=False)
        print(f"Exported {len(df)} rows to {path}")

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _init_db(self):
        with self._conn() as conn:
            conn.executescript(DB_SCHEMA)

    def _conn(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def _query(self, sql: str, params=()) -> pd.DataFrame:
        with self._conn() as conn:
            df = pd.read_sql_query(sql, conn, params=params)
        return df

    def _to_row(self, e: dict) -> tuple:
        ts = e.get("timestamp", datetime.now(timezone.utc))
        if isinstance(ts, datetime):
            ts = ts.isoformat()
        return (
            e.get("text", ""),
            ts,
            e.get("source", "unknown"),
            e.get("label", "neutral"),
            float(e.get("confidence", 0.0)),
            json.dumps(e.get("scores", {})),
            e.get("emoji", ""),
            e.get("color", ""),
            datetime.now(timezone.utc).isoformat(),
        )


# ---------------------------------------------------------------------------
# Quick test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    from datetime import timedelta

    store = MoodStore(":memory:")

    fake_entries = [
        {
            "text": "Feeling fantastic today!",
            "timestamp": datetime(2024, 1, 10, tzinfo=timezone.utc),
            "source": "test",
            "label": "joy",
            "confidence": 0.91,
            "scores": {"joy": 0.91, "sadness": 0.02, "neutral": 0.07},
            "emoji": "😊",
            "color": "#F9CB42",
        },
        {
            "text": "Had a rough day, feeling down.",
            "timestamp": datetime(2024, 1, 10, tzinfo=timezone.utc) + timedelta(hours=8),
            "source": "test",
            "label": "sadness",
            "confidence": 0.85,
            "scores": {"joy": 0.03, "sadness": 0.85, "neutral": 0.12},
            "emoji": "😢",
            "color": "#378ADD",
        },
        {
            "text": "Just another Tuesday.",
            "timestamp": datetime(2024, 1, 11, tzinfo=timezone.utc),
            "source": "test",
            "label": "neutral",
            "confidence": 0.78,
            "scores": {"joy": 0.10, "sadness": 0.12, "neutral": 0.78},
            "emoji": "😐",
            "color": "#888780",
        },
    ]

    n = store.save(fake_entries)
    print(f"Saved {n} entries. Total in DB: {store.count()}")
    print("\nDaily stats:")
    print(store.daily_stats()[["date", "count", "top_mood", "avg_conf"]].to_string(index=False))
    print("\nLabel distribution:")
    print(store.label_distribution().to_string())
