import streamlit as st
import pandas as pd
import plotly.express as px
from sqlalchemy import create_engine

st.set_page_config(page_title="App User Segmentation", layout="wide")

# ---- Dark theme ----
st.markdown("""
    <style>
    .stApp { background-color: #0e1117; color: #fafafa; }
    </style>
""", unsafe_allow_html=True)

# ---- Data load ----
@st.cache_data
def load_data():
    engine = create_engine("mysql+pymysql://root:9095@localhost:3306/hr_job_placement")
    return pd.read_sql("SELECT * FROM app_user_segments", con=engine)

df = load_data()

persona_map = {
    1: "High-Satisfaction Users",
    3: "Resilient/Tolerant Users",
    2: "Support-Dependent Users",
    0: "Silently Dissatisfied Users"
}
df["persona"] = df["cluster"].map(persona_map)

# ---- Sidebar navigation ----
st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", ["Cluster Overview", "User Lookup", "Model Quality & Caveats"])

# =========================================================
# PAGE 1: Cluster Overview + Persona Profiles
# =========================================================
if page == "Cluster Overview":
    st.title("📊 App User Segmentation Overview")

    col1, col2, col3, col4 = st.columns(4)
    counts = df["persona"].value_counts()
    for col, persona in zip([col1, col2, col3, col4], persona_map.values()):
        col.metric(persona, f"{counts.get(persona, 0):,}")

    st.subheader("Cluster Size Distribution")
    fig = px.pie(df, names="persona", hole=0.4,
                 color_discrete_sequence=px.colors.qualitative.Set2)
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Key Differentiating Signals by Persona")
    signal_cols = ["rating_given", "support_tickets_raised", "crash_events_last_30_days"]
    profile = df.groupby("persona")[signal_cols].mean().round(2).reset_index()
    fig2 = px.bar(profile.melt(id_vars="persona", value_vars=signal_cols),
                  x="persona", y="value", color="variable", barmode="group",
                  color_discrete_sequence=px.colors.qualitative.Set2)
    st.plotly_chart(fig2, use_container_width=True)

    st.subheader("Persona Descriptions & Recommended Actions")
    persona_info = {
        "High-Satisfaction Users": "Highest rating, no friction. → Loyalty programs, Premium upsell, testimonials.",
        "Resilient/Tolerant Users": "Good rating despite crashes. → Prioritize crash fixes to protect goodwill.",
        "Support-Dependent Users": "High support ticket volume. → Proactive outreach, improve self-serve support.",
        "Silently Dissatisfied Users": "Lowest rating, low complaints. → In-app surveys; highest hidden churn risk."
    }
    for persona, desc in persona_info.items():
        with st.expander(persona):
            st.write(desc)

# =========================================================
# PAGE 2: User Lookup
# =========================================================
elif page == "User Lookup":
    st.title("🔍 Individual User Lookup")

    user_id = st.number_input("Enter User ID", min_value=int(df["user_id"].min()),
                               max_value=int(df["user_id"].max()), step=1)

    user_row = df[df["user_id"] == user_id]
    if user_row.empty:
        st.warning("User ID not found.")
    else:
        row = user_row.iloc[0]
        st.subheader(f"User {user_id} — {row['persona']}")

        col1, col2, col3 = st.columns(3)
        col1.metric("Rating Given", row["rating_given"])
        col2.metric("Support Tickets", row["support_tickets_raised"])
        col3.metric("Crash Events", row["crash_events_last_30_days"])

        st.write("Full record:")
        st.dataframe(user_row.T)

# =========================================================
# PAGE 3: Model Quality & Caveats
# =========================================================
else:
    st.title("⚠️ Model Quality & Honest Caveats")

    col1, col2 = st.columns(2)
    col1.metric("Silhouette Score", "0.0649", help="Close to 0 = overlapping clusters, not distinct groups")
    col2.metric("PCA Variance Explained (2D)", "14.6%", help="Low — variance is spread across many features")

    st.markdown("""
    ### What this means
    - Behavioral engagement metrics (sessions, duration, clicks) and demographics 
      (age, subscription, device) show **no meaningful variation** across clusters.
    - The true differentiating signals are **rating_given**, **support_tickets_raised**, 
      and **crash_events_last_30_days** — this is a satisfaction/friction segmestreamntation, 
      not an engagement-intensity segmentation.
    - K=4 was chosen via elbow-method flattening, supported by business interpretability 
      of 4 actionable groups — not because clusters are statistically well-separated.
    - Users near cluster boundaries are effectively on a continuum; cluster assignment 
      should be read as a *tendency*, not a hard categorical truth.
    """)

    st.subheader("PCA Cluster Visualization (for reference)")
    fig3 = px.scatter(df, x="pca1", y="pca2", color="persona", opacity=0.4,
                       color_discrete_sequence=px.colors.qualitative.Set2)
    st.plotly_chart(fig3, use_container_width=True)