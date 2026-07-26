import streamlit as st
import pandas as pd
import numpy as np
import joblib
import sklearn
import plotly.express as px
from sklearn.cluster import KMeans

st.set_page_config(page_title="App User Segmentation", layout="wide")

# ---- Dark theme ----
st.markdown("""
    <style>
    .stApp { background-color: #0e1117; color: #fafafa; }
    </style>
""", unsafe_allow_html=True)

DEFAULT_CSV_PATH = "app_user_behavior_dataset.csv"

# ---------------------------------------------------------
# Load saved artifacts (trained scaler, kmeans, pca, labels)
# ---------------------------------------------------------
@st.cache_resource
def load_artifacts():
    return joblib.load("streamlit_artifacts.pkl")

artifacts = load_artifacts()
scaler = artifacts["scaler"]
kmeans = artifacts["kmeans"]
pca = artifacts["pca"]
cluster_features = artifacts["cluster_features"]
non_negative_cols = artifacts["non_negative_cols"]
label_map = artifacts["label_map"]              # cluster id -> segment name, from training
median_rating_train = artifacts["median_rating"]
train_sklearn_version = artifacts.get("sklearn_version")

# ---------------------------------------------------------
# Load data + run the same cleaning/feature-engineering/predict
# pipeline used during training (transform only, never re-fit)
# ---------------------------------------------------------
@st.cache_data
def load_and_score(csv_path):
    df = pd.read_csv(csv_path)

    if "rating_given" in df.columns:
        df["rating_given"] = df["rating_given"].fillna(median_rating_train)
    df = df.drop_duplicates()

    for col in non_negative_cols:
        if col in df.columns and (df[col] < 0).any():
            df[col] = df[col].clip(lower=0)

    df["clicks_per_minute"] = df["feature_clicks_per_session"] / (
        df["avg_session_duration_min"].replace(0, np.nan)
    )
    df["clicks_per_minute"] = df["clicks_per_minute"].fillna(0)
    df["activity_recency_ratio"] = df["sessions_per_week"] / (df["days_since_last_login"] + 1)

    X = df[cluster_features].copy()
    X_scaled = scaler.transform(X)
    df["cluster"] = kmeans.predict(X_scaled)
    df["segment"] = df["cluster"].map(label_map)

    pca_components = pca.transform(X_scaled)
    df["pca1"] = pca_components[:, 0]
    df["pca2"] = pca_components[:, 1]

    # Separate reference clustering: fit KMeans directly on the 2D PCA
    # coordinates (mirrors notebook Cell 33 / "cluster_pca"). This is NOT
    # the deployed model — it's fit only for visualization purposes, so it
    # will always look more separated than the real 19-feature clustering.
    kmeans_pca = KMeans(n_clusters=len(label_map), random_state=42, n_init=10)
    df["cluster_pca"] = kmeans_pca.fit_predict(pca_components)

    return df

try:
    df = load_and_score(DEFAULT_CSV_PATH)
except FileNotFoundError:
    st.error(f"Could not find '{DEFAULT_CSV_PATH}'. Place it in the same folder as app.py.")
    st.stop()

segment_order = list(dict.fromkeys(label_map.values()))

# ---------------------------------------------------------
# Persona descriptions & recommended actions
# (based on the real differentiating signals found during analysis:
#  recency/activity_recency_ratio, crash_events, support_tickets)
# ---------------------------------------------------------
persona_info = {
    "High Engagement Users": "Highest sessions/week and most recent logins. → Loyalty rewards, premium-tier offers, early feature access.",
    "Moderate Engagement Users": "Largest segment, steady average usage, fewest crash events and support tickets. → Nudge campaigns, feature discovery prompts.",
    "Occasional Users": "Usage close to average but with more crash events. → Re-engagement pushes; investigate reliability impact.",
    "Low Engagement / At-Risk Users": "Elevated support tickets raised. → Proactive support outreach, retention offers, onboarding refresh.",
}

# ---- Sidebar navigation ----
st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", ["Cluster Overview", "User Lookup", "Model Quality & Caveats"])

# =========================================================
# PAGE 1: Cluster Overview + Persona Profiles
# =========================================================
if page == "Cluster Overview":
    st.title("📊 App User Segmentation Overview")

    cols = st.columns(len(segment_order))
    counts = df["segment"].value_counts()
    for col, segment in zip(cols, segment_order):
        col.metric(segment, f"{counts.get(segment, 0):,}")

    st.subheader("Segment Size Distribution")
    fig = px.pie(df, names="segment", hole=0.4,
                 color_discrete_sequence=px.colors.qualitative.Set2)
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Segment Descriptions & Recommended Actions")
    for segment in segment_order:
        with st.expander(segment):
            st.write(persona_info.get(segment, "No description available."))

# =========================================================
# PAGE 2: User Lookup
# =========================================================
elif page == "User Lookup":
    st.title("🔍 Individual User Lookup")

    if "user_id" not in df.columns:
        st.warning("This dataset has no 'user_id' column, so individual lookup isn't available.")
    else:
        user_id = st.number_input(
            "Enter User ID",
            min_value=int(df["user_id"].min()),
            max_value=int(df["user_id"].max()),
            step=1,
        )

        user_row = df[df["user_id"] == user_id]
        if user_row.empty:
            st.warning("User ID not found.")
        else:
            row = user_row.iloc[0]
            st.subheader(f"User {user_id} — {row['segment']}")

            col1, col2, col3 = st.columns(3)
            col1.metric("Rating Given", row.get("rating_given", "N/A"))
            col2.metric("Support Tickets", row.get("support_tickets_raised", "N/A"))
            col3.metric("Crash Events", row.get("crash_events_last_30_days", "N/A"))

            st.write("Full record:")
            st.dataframe(user_row.T)

            st.subheader("KMeans Clusters on PCA Components")
            st.caption(
                "Reference view (cluster fit directly on PCA coordinates — see 'Model Quality & "
                "Caveats' for why this looks cleaner than the real model). Selected user is highlighted."
            )
            fig_lookup = px.scatter(
                df, x="pca1", y="pca2", color=df["cluster_pca"].astype(str),
                opacity=0.4, color_discrete_sequence=px.colors.qualitative.Set2,
                labels={"color": "Cluster PCA"},
            )
            fig_lookup.add_scatter(
                x=[row["pca1"]], y=[row["pca2"]],
                mode="markers",
                marker=dict(size=16, color="white", line=dict(width=2, color="black"), symbol="star"),
                name=f"User {user_id}",
            )
            st.plotly_chart(fig_lookup, use_container_width=True)

# =========================================================
# PAGE 3: Model Quality & Caveats
# =========================================================
else:
    st.title("⚠️ Model Quality & Honest Caveats")

    col1, col2 = st.columns(2)
    col1.metric("Silhouette Score", "0.0675", help="Close to 0 = overlapping clusters, not distinct groups")
    col2.metric("PCA Variance Explained (2D)", "15.75%", help="Low — variance is spread across many features")

    st.markdown("""
    ### What this means
    - Core engagement metrics (sessions/week, session duration, daily active minutes,
      engagement_score, churn_risk_score) show **very little variation** across segments.
    - The real differentiating signals are **activity_recency_ratio** (recency),
      **crash_events_last_30_days**, and **support_tickets_raised** — this is closer to
      a recency/reliability/support-friction segmentation than a pure engagement-intensity one.
    - K = 4 was chosen from elbow/silhouette analysis and kept for business interpretability
      (four actionable groups) — not because the clusters are statistically well-separated.
    - Users near segment boundaries sit on a continuum; segment assignment should be read
      as a *tendency*, not a hard categorical truth.
    """)

    st.subheader("Two Different PCA Views — and Why They Look Different")
    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown("**Real model, projected onto PCA axes**")
        st.caption("Clusters from the actual 19-feature model, just plotted on 2D PCA axes for viewing.")
        fig3 = px.scatter(df, x="pca1", y="pca2", color="segment", opacity=0.4,
                           color_discrete_sequence=px.colors.qualitative.Set2)
        st.plotly_chart(fig3, use_container_width=True)

    with col_b:
        st.markdown("**Separate KMeans fit directly on PCA coordinates**")
        st.caption("A second, reference-only model fit on just 2 dimensions — always looks cleaner, but is NOT the deployed model.")
        fig4 = px.scatter(df, x="pca1", y="pca2", color=df["cluster_pca"].astype(str),
                           opacity=0.6, color_discrete_sequence=px.colors.qualitative.Set2,
                           labels={"color": "Cluster PCA"})
        st.plotly_chart(fig4, use_container_width=True)

    st.info(
        "The right-hand plot looks more separated because it's fit directly on the same "
        "2 dimensions being displayed — it will always look clean. The left-hand plot is "
        "your real, deployed segmentation, just viewed through a 2D lens that only captures "
        "15.75% of the original variance. The left plot is the one that matches your actual "
        "predictions elsewhere in this app."
    )