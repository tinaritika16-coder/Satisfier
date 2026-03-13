"""
app.py
Streamlit dashboard for the Mess Feedback Satisfaction Predictor.
Shows live data, model info, prediction UI, and data visualizations.
"""

import streamlit as st
import pandas as pd
import sqlite3
import joblib
import json
import os
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ─── Page Config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Satisfier – Satisfaction Predictor",
    page_icon="🍽️",
    layout="wide"
)

# ─── Custom CSS ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;600;700&family=JetBrains+Mono:wght@400;600&display=swap');

    html, body, [class*="css"] { font-family: 'Space Grotesk', sans-serif; }
    h1 { font-weight: 700 !important; letter-spacing: -1px; }
    h2, h3 { font-weight: 600 !important; }

    .metric-card {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
        border: 1px solid #0f3460;
        border-radius: 12px;
        padding: 20px 24px;
        color: white;
        text-align: center;
    }
    .metric-card .label {
        font-size: 12px;
        letter-spacing: 2px;
        text-transform: uppercase;
        color: #888;
        margin-bottom: 8px;
    }
    .metric-card .value {
        font-size: 32px;
        font-weight: 700;
        color: #e94560;
        font-family: 'JetBrains Mono', monospace;
    }
    .metric-card .sub {
        font-size: 13px;
        color: #aaa;
        margin-top: 4px;
    }

    .model-badge {
        display: inline-block;
        background: #e94560;
        color: white;
        padding: 4px 14px;
        border-radius: 20px;
        font-size: 13px;
        font-weight: 600;
        letter-spacing: 0.5px;
    }
    .predict-result {
        border-radius: 12px;
        padding: 18px 24px;
        margin-top: 12px;
        font-size: 22px;
        font-weight: 700;
        text-align: center;
    }
    .satisfied { background: #0d2818; color: #4ade80; border: 1px solid #4ade80; }
    .not-satisfied { background: #2d0d0d; color: #f87171; border: 1px solid #f87171; }
    div[data-testid="stSelectbox"] label { font-weight: 600; }
</style>
""", unsafe_allow_html=True)


# ─── Load Data ───────────────────────────────────────────────────────────────
@st.cache_data(ttl=60)
def load_data():
    if not os.path.exists("mess_feedback.db"):
        st.error("❌ Database not found. Run `python data_generator.py` first.")
        st.stop()
    conn = sqlite3.connect("mess_feedback.db")
    df = pd.read_sql_query("SELECT * FROM mess_feedback", conn)
    conn.close()
    return df

@st.cache_resource
def load_model():
    if not os.path.exists("models/best_model.pkl"):
        st.error("❌ Model not found. Run `python train_model.py` first.")
        st.stop()
    return joblib.load("models/best_model.pkl")

@st.cache_data
def load_metadata():
    if not os.path.exists("models/model_metadata.json"):
        return None
    with open("models/model_metadata.json") as f:
        return json.load(f)

df = load_data()
model = load_model()
meta = load_metadata()


# ─── Header ──────────────────────────────────────────────────────────────────
st.markdown("# 🍽️ Satisfier — Satisfaction Predictor")
st.markdown("**University Mess Feedback Analysis & Prediction Dashboard**")
st.divider()


# ─── Model Info Row ──────────────────────────────────────────────────────────
if meta:
    st.markdown("### 🤖 Active Model")
    col_m1, col_m2, col_m3, col_m4, col_m5 = st.columns(5)

    with col_m1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="label">Current Model</div>
            <div class="value" style="font-size:18px;">{meta['best_model']}</div>
            <div class="sub">Best performing</div>
        </div>""", unsafe_allow_html=True)

    with col_m2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="label">Accuracy</div>
            <div class="value">{meta['accuracy']*100:.1f}%</div>
            <div class="sub">Test set</div>
        </div>""", unsafe_allow_html=True)

    with col_m3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="label">RMSE</div>
            <div class="value">{meta['rmse']:.4f}</div>
            <div class="sub">Lower is better</div>
        </div>""", unsafe_allow_html=True)

    with col_m4:
        st.markdown(f"""
        <div class="metric-card">
            <div class="label">Training Samples</div>
            <div class="value">{meta['training_samples']}</div>
            <div class="sub">Records used</div>
        </div>""", unsafe_allow_html=True)

    with col_m5:
        st.markdown(f"""
        <div class="metric-card">
            <div class="label">Last Trained</div>
            <div class="value" style="font-size:13px;">{meta['trained_at']}</div>
            <div class="sub">Retrained weekly</div>
        </div>""", unsafe_allow_html=True)

    # Model comparison table
    st.markdown("#### All Model Comparison")
    comp_data = {
        "Model": list(meta["all_results"].keys()),
        "Accuracy": [f"{v['accuracy']*100:.1f}%" for v in meta["all_results"].values()],
        "RMSE": [f"{v['rmse']:.4f}" for v in meta["all_results"].values()],
        "Status": ["✅ Active" if k == meta["best_model"] else "—" for k in meta["all_results"].keys()]
    }
    st.dataframe(pd.DataFrame(comp_data), use_container_width=True, hide_index=True)

st.divider()


# ─── Prediction UI ───────────────────────────────────────────────────────────
st.markdown("### 🔮 Predict Student Satisfaction")
st.caption("Select the mess conditions below and hit **Predict** to get the model's verdict.")

col1, col2, col3, col4, col5 = st.columns(5)

with col1:
    food = st.selectbox("🍛 Food Quality", ["Poor", "Average", "Good"])
with col2:
    clean = st.selectbox("🧹 Cleanliness", ["Poor", "Average", "Good"])
with col3:
    menu = st.selectbox("📋 Menu Variety", ["Poor", "Average", "Good"])
with col4:
    wait = st.selectbox("⏱️ Waiting Time", ["Long", "Medium", "Short"])
with col5:
    staff = st.selectbox("👨‍🍳 Staff Behavior", ["Bad", "Okay", "Good"])

if st.button("🔍 Predict Satisfaction", use_container_width=True):
    input_df = pd.DataFrame([{
        "Food_Quality": food,
        "Cleanliness": clean,
        "Menu_Variety": menu,
        "Waiting_Time_Rating": wait,
        "Staff_Behavior": staff
    }])
    result = model.predict(input_df)[0]
    proba = model.predict_proba(input_df)[0]
    classes = model.classes_.tolist()
    confidence = proba[classes.index(result)] * 100

    css_class = "satisfied" if result == "Satisfied" else "not-satisfied"
    icon = "✅" if result == "Satisfied" else "❌"
    st.markdown(f"""
    <div class="predict-result {css_class}">
        {icon} Prediction: <strong>{result}</strong>
        &nbsp;&nbsp;|&nbsp;&nbsp;
        Confidence: {confidence:.1f}%
    </div>""", unsafe_allow_html=True)

st.divider()


# ─── Data Analysis Visualizations ────────────────────────────────────────────
st.markdown("### 📊 Data Insights")

tab1, tab2, tab3 = st.tabs(["Distribution", "Satisfaction Breakdown", "Correlation Heatmap"])

with tab1:
    fig = make_subplots(rows=1, cols=5,
        subplot_titles=["Food Quality", "Cleanliness", "Menu Variety", "Waiting Time", "Staff Behavior"])

    cols_to_plot = ["Food_Quality", "Cleanliness", "Menu_Variety", "Waiting_Time_Rating", "Staff_Behavior"]
    colors = ["#e94560", "#0f3460", "#533483", "#e84393", "#2d6a4f"]

    for i, col in enumerate(cols_to_plot):
        counts = df[col].value_counts().reset_index()
        counts.columns = [col, "count"]
        fig.add_trace(
            go.Bar(x=counts[col], y=counts["count"],
                   marker_color=colors[i], name=col, showlegend=False),
            row=1, col=i+1
        )

    fig.update_layout(height=350, template="plotly_dark",
                      plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig, use_container_width=True)

with tab2:
    c1, c2 = st.columns(2)
    with c1:
        sat_counts = df["Overall_Satisfaction"].value_counts().reset_index()
        sat_counts.columns = ["Satisfaction", "Count"]
        fig2 = px.pie(sat_counts, values="Count", names="Satisfaction",
                      color_discrete_sequence=["#4ade80", "#f87171"],
                      title="Overall Satisfaction Split",
                      template="plotly_dark")
        fig2.update_layout(paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig2, use_container_width=True)

    with c2:
        grp = df.groupby(["Food_Quality", "Overall_Satisfaction"]).size().reset_index(name="count")
        fig3 = px.bar(grp, x="Food_Quality", y="count", color="Overall_Satisfaction",
                      barmode="group", title="Satisfaction by Food Quality",
                      color_discrete_map={"Satisfied": "#4ade80", "Not Satisfied": "#f87171"},
                      template="plotly_dark",
                      category_orders={"Food_Quality": ["Poor", "Average", "Good"]})
        fig3.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig3, use_container_width=True)

with tab3:
    encode_map = {
        "Poor": 0, "Average": 1, "Good": 2,
        "Bad": 0, "Okay": 1,
        "Long": 0, "Medium": 1, "Short": 2,
        "Not Satisfied": 0, "Satisfied": 1
    }
    df_enc = df.drop(columns=[c for c in ["id", "created_at"] if c in df.columns]).replace(encode_map)
    corr = df_enc.corr(numeric_only=True)
    fig4 = px.imshow(corr, text_auto=True, color_continuous_scale="RdBu",
                     title="Feature Correlation Heatmap", template="plotly_dark")
    fig4.update_layout(paper_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig4, use_container_width=True)

st.divider()

# ─── Raw Data Preview ─────────────────────────────────────────────────────────
with st.expander("📂 View Raw Data (last 20 rows)"):
    st.dataframe(df.tail(20), use_container_width=True)

st.caption("Satisfier v2.0 · Mess Feedback Satisfaction Predictor · Weekly Retrained")
