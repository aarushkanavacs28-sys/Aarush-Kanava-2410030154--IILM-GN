"""
dashboard.py — Streamlit dashboard for mood detection.

Run with:
    streamlit run dashboard.py

Features
--------
  - Upload logs (txt / csv / jsonl) or paste text directly
  - Choose classification backend (Transformer or VADER)
  - Mood timeline chart (line + scatter)
  - Calendar heatmap of daily dominant mood
  - Mood distribution donut chart
  - Per-label confidence boxplot
  - Word cloud per mood label
  - Streak detector (consecutive negative days)
  - Export to CSV
"""

import json
from datetime import datetime, timezone

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from ingest import load_logs
from classifier import MoodClassifier, EMOTION_COLOR, EMOTION_EMOJI
from storage import MoodStore

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Mood Detection",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Sidebar — config
# ---------------------------------------------------------------------------

with st.sidebar:
    st.title("🧠 Mood Detection")
    st.markdown("---")

    backend = st.radio(
        "Classification backend",
        ["transformer", "vader"],
        help="Transformer is more accurate; VADER is faster and requires no GPU.",
    )

    db_path = st.text_input("Database path", value="mood_logs.db")
    store = MoodStore(db_path)

    st.markdown("---")
    st.caption(f"Entries in DB: **{store.count()}**")

    if st.button("🗑️ Clear database", type="secondary"):
        store.clear()
        st.success("Database cleared.")
        st.rerun()

    if store.count() > 0:
        if st.button("📥 Export CSV"):
            store.export_csv("mood_export.csv")
            st.success("Exported to mood_export.csv")


# ---------------------------------------------------------------------------
# Classifier (cached so it's only loaded once)
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner="Loading model…")
def get_classifier(b: str) -> MoodClassifier:
    return MoodClassifier(backend=b)


clf = get_classifier(backend)


# ---------------------------------------------------------------------------
# Input section
# ---------------------------------------------------------------------------

st.header("📥 Add log entries")

input_tab, upload_tab = st.tabs(["Paste text", "Upload file"])

with input_tab:
    raw_text = st.text_area(
        "One entry per line (optionally prefix with date: 2024-01-15: text)",
        height=160,
        placeholder="2024-01-15: Had a really productive day!\nFeeling anxious about tomorrow's meeting.",
    )
    if st.button("Analyse", type="primary", key="analyse_text"):
        if raw_text.strip():
            with st.spinner("Classifying…"):
                lines = [l for l in raw_text.splitlines() if l.strip()]
                entries = load_logs(lines)
                results = clf.predict_batch(entries)
                store.save(results)
            st.success(f"✅ Saved {len(results)} entries.")
            st.rerun()
        else:
            st.warning("Please enter some text.")

with upload_tab:
    uploaded = st.file_uploader("Upload .txt, .csv, or .jsonl", type=["txt", "csv", "jsonl"])
    if uploaded and st.button("Analyse file", type="primary", key="analyse_file"):
        tmp_path = f"/tmp/{uploaded.name}"
        with open(tmp_path, "wb") as f:
            f.write(uploaded.read())
        with st.spinner("Loading and classifying…"):
            entries = load_logs(tmp_path)
            results = clf.predict_batch(entries)
            store.save(results)
        st.success(f"✅ Saved {len(results)} entries from {uploaded.name}.")
        st.rerun()


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

st.markdown("---")
df_raw = store.load_all()

if df_raw.empty:
    st.info("No data yet. Add some entries above to get started.")
    st.stop()

df = df_raw.copy()
df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
df["date"] = df["timestamp"].dt.date
df["scores"] = df["scores"].apply(json.loads)


# ---------------------------------------------------------------------------
# Date filter
# ---------------------------------------------------------------------------

col_l, col_r = st.columns(2)
min_date = df["date"].min()
max_date = df["date"].max()

start_date = col_l.date_input("From", value=min_date, min_value=min_date, max_value=max_date)
end_date   = col_r.date_input("To",   value=max_date, min_value=min_date, max_value=max_date)

mask = (df["date"] >= start_date) & (df["date"] <= end_date)
df = df[mask]

if df.empty:
    st.warning("No entries in the selected date range.")
    st.stop()


# ---------------------------------------------------------------------------
# Summary cards
# ---------------------------------------------------------------------------

total      = len(df)
top_label  = df["label"].value_counts().idxmax()
avg_conf   = df["confidence"].mean()
streak     = _negative_streak(df)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Total entries",   total)
c2.metric("Top mood",        f"{EMOTION_EMOJI.get(top_label, '')} {top_label}")
c3.metric("Avg confidence",  f"{avg_conf:.0%}")
c4.metric("Negative streak", f"{streak} day{'s' if streak != 1 else ''}", delta_color="inverse" if streak > 2 else "off")


def _negative_streak(df: pd.DataFrame) -> int:
    """Count current consecutive days ending on the most recent date where top mood is negative."""
    negative_labels = {"sadness", "anger", "fear", "disgust", "negative"}
    daily = df.groupby("date")["label"].apply(lambda x: x.value_counts().idxmax()).reset_index()
    daily = daily.sort_values("date")
    streak = 0
    for _, row in daily[::-1].iterrows():
        if row["label"] in negative_labels:
            streak += 1
        else:
            break
    return streak


# Patch: call after definition
streak = _negative_streak(df)
c4.empty()
c4.metric("Negative streak", f"{streak} day{'s' if streak != 1 else ''}", delta_color="inverse" if streak > 2 else "off")
if streak >= 3:
    st.warning(f"⚠️ {streak} consecutive days with a negative dominant mood. Consider checking in.")


st.markdown("---")


# ---------------------------------------------------------------------------
# Tab layout for charts
# ---------------------------------------------------------------------------

tab1, tab2, tab3, tab4 = st.tabs(["📈 Timeline", "📊 Distribution", "🗓️ Heatmap", "☁️ Word clouds"])

# ---- Tab 1: Timeline -------------------------------------------------------
with tab1:
    daily = df.groupby("date").agg(
        top_mood=("label", lambda x: x.value_counts().idxmax()),
        avg_conf=("confidence", "mean"),
        count=("label", "count"),
    ).reset_index()
    daily["color"] = daily["top_mood"].map(EMOTION_COLOR)
    daily["emoji"] = daily["top_mood"].map(EMOTION_EMOJI)

    fig_line = go.Figure()
    fig_line.add_trace(go.Scatter(
        x=daily["date"],
        y=daily["avg_conf"],
        mode="lines+markers",
        marker=dict(color=daily["color"], size=10, line=dict(width=1, color="white")),
        line=dict(color="#cccccc", width=1.5),
        text=daily["top_mood"] + " " + daily["emoji"],
        hovertemplate="%{x}<br>%{text}<br>Confidence: %{y:.0%}<extra></extra>",
    ))
    fig_line.update_layout(
        title="Daily mood confidence",
        xaxis_title="Date",
        yaxis_title="Avg confidence",
        yaxis=dict(tickformat=".0%", range=[0, 1.05]),
        height=340,
        margin=dict(l=0, r=0, t=40, b=0),
    )
    st.plotly_chart(fig_line, use_container_width=True)

    # Stacked area — score over time per label
    scores_df = pd.DataFrame(df["scores"].tolist(), index=df.index)
    scores_df["date"] = df["date"].values
    score_daily = scores_df.groupby("date").mean().reset_index()
    score_cols = [c for c in score_daily.columns if c != "date"]
    fig_area = px.area(
        score_daily,
        x="date",
        y=score_cols,
        title="Mood score distribution over time",
        color_discrete_map=EMOTION_COLOR,
        labels={"value": "mean score", "variable": "mood"},
    )
    fig_area.update_layout(height=320, margin=dict(l=0, r=0, t=40, b=0))
    st.plotly_chart(fig_area, use_container_width=True)


# ---- Tab 2: Distribution ---------------------------------------------------
with tab2:
    col_a, col_b = st.columns(2)

    with col_a:
        dist = df["label"].value_counts().reset_index()
        dist.columns = ["label", "count"]
        dist["color"] = dist["label"].map(EMOTION_COLOR)
        fig_donut = px.pie(
            dist,
            names="label",
            values="count",
            hole=0.55,
            color="label",
            color_discrete_map=EMOTION_COLOR,
            title="Mood distribution",
        )
        fig_donut.update_traces(textinfo="label+percent")
        fig_donut.update_layout(showlegend=False, height=360, margin=dict(l=0, r=0, t=40, b=0))
        st.plotly_chart(fig_donut, use_container_width=True)

    with col_b:
        fig_box = px.box(
            df,
            x="label",
            y="confidence",
            color="label",
            color_discrete_map=EMOTION_COLOR,
            title="Confidence per mood",
            points="outliers",
        )
        fig_box.update_layout(showlegend=False, height=360, margin=dict(l=0, r=0, t=40, b=0))
        st.plotly_chart(fig_box, use_container_width=True)

    # Raw data table
    with st.expander("View raw data"):
        st.dataframe(
            df[["timestamp", "text", "label", "confidence", "emoji"]].sort_values(
                "timestamp", ascending=False
            ),
            use_container_width=True,
            height=320,
        )


# ---- Tab 3: Calendar heatmap -----------------------------------------------
with tab3:
    try:
        import calplot
        import matplotlib.pyplot as plt
        import matplotlib

        daily_mood = df.groupby("date")["label"].apply(lambda x: x.value_counts().idxmax())
        label_to_int = {
            "joy": 2, "positive": 2,
            "surprise": 1,
            "neutral": 0,
            "fear": -1, "disgust": -1,
            "sadness": -2, "negative": -2,
            "anger": -3,
        }
        daily_series = pd.Series(
            [label_to_int.get(l, 0) for l in daily_mood.values],
            index=pd.to_datetime(list(daily_mood.index)),
        )

        fig_cal, axes = calplot.calplot(
            daily_series,
            cmap="RdYlGn",
            colorbar=False,
            suptitle="Mood calendar  (green = positive, red = negative)",
        )
        st.pyplot(fig_cal, use_container_width=True)
        plt.close(fig_cal)

    except ImportError:
        st.info("Install `calplot` to see the calendar heatmap: `pip install calplot`")

        # Fallback: simple heatmap via plotly
        daily_mood_df = (
            df.groupby("date")["label"]
            .apply(lambda x: x.value_counts().idxmax())
            .reset_index()
        )
        daily_mood_df.columns = ["date", "mood"]
        daily_mood_df["date"] = pd.to_datetime(daily_mood_df["date"])
        daily_mood_df["week"] = daily_mood_df["date"].dt.isocalendar().week.astype(str)
        daily_mood_df["dow"]  = daily_mood_df["date"].dt.day_name()

        fig_heat = px.density_heatmap(
            daily_mood_df,
            x="week",
            y="dow",
            z=None,
            title="Entry density by week/day",
        )
        fig_heat.update_layout(height=320)
        st.plotly_chart(fig_heat, use_container_width=True)


# ---- Tab 4: Word clouds ----------------------------------------------------
with tab4:
    try:
        from wordcloud import WordCloud
        import matplotlib.pyplot as plt

        labels_present = df["label"].unique().tolist()
        selected_label = st.selectbox("Pick a mood to inspect", sorted(labels_present))

        subset = df[df["label"] == selected_label]["text"]
        if subset.empty:
            st.info("No entries for this mood.")
        else:
            text_blob = " ".join(subset.tolist())
            color = EMOTION_COLOR.get(selected_label, "#888780")

            wc = WordCloud(
                width=800,
                height=400,
                background_color="white",
                colormap="viridis",
                max_words=80,
                collocations=False,
            ).generate(text_blob)

            fig_wc, ax = plt.subplots(figsize=(10, 5))
            ax.imshow(wc, interpolation="bilinear")
            ax.axis("off")
            ax.set_title(
                f"{EMOTION_EMOJI.get(selected_label, '')} Top words for '{selected_label}'",
                fontsize=14,
            )
            st.pyplot(fig_wc, use_container_width=True)
            plt.close(fig_wc)

    except ImportError:
        st.info("Install `wordcloud` and `matplotlib` for word clouds.")
