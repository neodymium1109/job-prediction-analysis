"""
Step 7: Streamlit Dashboard — Interactive (Plotly)
All data from MySQL. Charts are fully interactive (hover, zoom, filter).
Run with: streamlit run src/07_streamlit_dashboard.py
"""

import os
import warnings
warnings.filterwarnings("ignore")

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from dotenv import load_dotenv

load_dotenv()

BASE_DIR  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR  = os.path.join(BASE_DIR, "models")
REPORTS_DIR = os.path.join(BASE_DIR, "reports")

BEST_MODEL_PATH = os.path.join(MODELS_DIR, "best_model.pkl")
METRICS_PATH    = os.path.join(REPORTS_DIR, "model_metrics.csv")
SCALER_PATH     = os.path.join(MODELS_DIR, "scaler.pkl")
ENCODERS_PATH   = os.path.join(MODELS_DIR, "label_encoders.pkl")
COL_ORDER_PATH  = os.path.join(MODELS_DIR, "feature_columns.pkl")
TARGET_COL = "placement_status"

st.set_page_config(
    page_title="Job Acceptance Prediction",
    page_icon="💼",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ── MySQL ─────────────────────────────────────────────────────────────────────

@st.cache_resource
def get_connection():
    import mysql.connector
    try:
        return mysql.connector.connect(
            host=os.getenv("DB_HOST", "localhost"),
            port=int(os.getenv("DB_PORT", 3306)),
            database=os.getenv("DB_NAME", "job_acceptance_db"),
            user=os.getenv("DB_USER", "root"),
            password=os.getenv("DB_PASSWORD", ""),
        )
    except Exception:
        return None


def run_query(sql, params=None):
    conn = get_connection()
    if conn is None:
        return None
    try:
        if not conn.is_connected():
            conn.reconnect()
        return pd.read_sql(sql, conn, params=params)
    except Exception as e:
        st.error(f"Query error: {e}")
        return None


@st.cache_data(ttl=300)
def load_candidates():
    return run_query("SELECT * FROM candidates")


@st.cache_data(ttl=300)
def load_acceptance_by(column):
    return run_query(f"""
        SELECT `{column}`,
               COUNT(*)                              AS total,
               SUM(placement_status)                 AS accepted,
               ROUND(AVG(placement_status) * 100, 2) AS acceptance_rate
        FROM candidates
        GROUP BY `{column}`
        ORDER BY acceptance_rate DESC
    """)


@st.cache_data(ttl=300)
def load_predictions_log():
    return run_query("SELECT * FROM predictions ORDER BY predicted_at DESC LIMIT 200")


@st.cache_resource
def load_model():
    if not os.path.exists(BEST_MODEL_PATH):
        return None
    import joblib
    return joblib.load(BEST_MODEL_PATH)


@st.cache_resource
def load_artifacts():
    import joblib
    scaler    = joblib.load(SCALER_PATH)    if os.path.exists(SCALER_PATH)    else None
    encoders  = joblib.load(ENCODERS_PATH)  if os.path.exists(ENCODERS_PATH)  else {}
    col_order = joblib.load(COL_ORDER_PATH) if os.path.exists(COL_ORDER_PATH) else None
    return scaler, encoders, col_order


@st.cache_data(ttl=600)
def load_metrics():
    return pd.read_csv(METRICS_PATH) if os.path.exists(METRICS_PATH) else None


# ── Sidebar ───────────────────────────────────────────────────────────────────

pages = ["Overview", "EDA", "Predict", "Model Performance", "Predictions Log"]
page  = st.sidebar.radio("Navigate", pages)
st.sidebar.markdown("---")
st.sidebar.markdown("**Job Acceptance Prediction System**")
st.sidebar.caption("Data: MySQL  ·  Charts: Plotly  ·  Model: scikit-learn")
if get_connection():
    st.sidebar.success("MySQL connected")
else:
    st.sidebar.error("MySQL not connected")


# ── Page 1: Overview ─────────────────────────────────────────────────────────

if page == "Overview":
    st.title("📊 Job Acceptance Prediction System")
    st.subheader("Dataset Overview")

    summary = run_query("""
        SELECT
            COUNT(*)                                     AS total_records,
            SUM(placement_status)                        AS total_accepted,
            ROUND(AVG(placement_status) * 100, 2)        AS acceptance_rate_pct,
            ROUND(AVG(age_years), 1)                     AS avg_age,
            ROUND(AVG(technical_score), 1)               AS avg_technical_score,
            ROUND(AVG(years_of_experience), 1)           AS avg_experience
        FROM candidates
    """)
    if summary is None or summary.empty:
        st.error("Cannot connect to MySQL. Check your .env credentials.")
        st.stop()

    s = summary.iloc[0]
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Records",       f"{int(s['total_records']):,}")
    c2.metric("Accepted",            f"{int(s['total_accepted']):,}")
    c3.metric("Acceptance Rate",     f"{s['acceptance_rate_pct']}%")
    c4.metric("Avg Age",             f"{s['avg_age']} yrs")
    c5.metric("Avg Technical Score", f"{s['avg_technical_score']}")

    st.markdown("---")
    col_a, col_b = st.columns(2)

    with col_a:
        dist = run_query("""
            SELECT CASE WHEN placement_status=1 THEN 'Accepted' ELSE 'Rejected' END AS outcome,
                   COUNT(*) AS count
            FROM candidates GROUP BY placement_status
        """)
        if dist is not None:
            fig = px.pie(dist, names="outcome", values="count",
                         title="Job Offer Outcome",
                         color="outcome",
                         color_discrete_map={"Accepted": "#4C72B0", "Rejected": "#DD8452"},
                         hole=0.4)
            fig.update_traces(textinfo="percent+value", hovertemplate="%{label}<br>Count: %{value}<extra></extra>")
            st.plotly_chart(fig, use_container_width=True)

    with col_b:
        gender_data = load_acceptance_by("gender")
        if gender_data is not None:
            fig = px.bar(gender_data, x="gender", y="acceptance_rate",
                         text="acceptance_rate", title="Acceptance Rate by Gender (%)",
                         color="acceptance_rate", color_continuous_scale="Blues",
                         labels={"acceptance_rate": "Acceptance Rate (%)", "gender": "Gender"})
            fig.update_traces(texttemplate="%{text}%", textposition="outside")
            fig.update_layout(coloraxis_showscale=False)
            st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")
    st.subheader("Sample Records from MySQL")
    sample = run_query("SELECT * FROM candidates LIMIT 10")
    if sample is not None:
        st.dataframe(sample, use_container_width=True)


# ── Page 2: EDA ──────────────────────────────────────────────────────────────

elif page == "EDA":
    st.title("🔍 Exploratory Data Analysis")

    df = load_candidates()
    if df is None or df.empty:
        st.error("Cannot load data from MySQL.")
        st.stop()

    num_df  = df.select_dtypes(include=[np.number])
    num_cols = [c for c in num_df.columns if c != TARGET_COL]
    cat_cols = [c for c in df.select_dtypes(include=["object"]).columns if c != TARGET_COL and df[c].nunique() <= 20]

    # ── Acceptance rate by categorical ──
    st.subheader("Acceptance Rate by Categorical Feature")
    sel_cat = st.selectbox("Select feature", cat_cols, key="cat_sel")
    rates   = load_acceptance_by(sel_cat)
    if rates is not None:
        fig = px.bar(rates, x=sel_cat, y="acceptance_rate",
                     text="acceptance_rate",
                     color="acceptance_rate", color_continuous_scale="Blues",
                     title=f"Acceptance Rate by {sel_cat} (%)",
                     labels={"acceptance_rate": "Acceptance Rate (%)", sel_cat: sel_cat},
                     hover_data={"total": True, "accepted": True})
        fig.update_traces(texttemplate="%{text}%", textposition="outside")
        fig.update_layout(coloraxis_showscale=False, xaxis_tickangle=-30)
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    # ── Feature distribution by outcome ──
    st.subheader("Feature Distribution by Outcome")
    sel_num = st.selectbox("Select numerical feature", num_cols, key="num_sel")
    df["Outcome"] = df[TARGET_COL].map({0: "Rejected", 1: "Accepted"})
    fig = px.histogram(df, x=sel_num, color="Outcome", barmode="overlay",
                       nbins=50, opacity=0.7,
                       color_discrete_map={"Accepted": "#4C72B0", "Rejected": "#DD8452"},
                       title=f"{sel_num} Distribution by Outcome",
                       labels={sel_num: sel_num, "count": "Count"})
    fig.update_layout(bargap=0.05)
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    # ── Box plot ──
    st.subheader("Box Plot — Spread by Outcome")
    sel_box = st.selectbox("Select feature for box plot", num_cols, key="box_sel")
    fig = px.box(df, x="Outcome", y=sel_box, color="Outcome",
                 color_discrete_map={"Accepted": "#4C72B0", "Rejected": "#DD8452"},
                 title=f"{sel_box} by Outcome",
                 points="outliers")
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    # ── Scatter plot ──
    st.subheader("Scatter Plot — Two Features")
    c1, c2 = st.columns(2)
    x_feat = c1.selectbox("X axis", num_cols, index=0, key="scatter_x")
    y_feat = c2.selectbox("Y axis", num_cols, index=1 if len(num_cols) > 1 else 0, key="scatter_y")
    sample_df = df.sample(min(3000, len(df)), random_state=42)
    fig = px.scatter(sample_df, x=x_feat, y=y_feat, color="Outcome",
                     color_discrete_map={"Accepted": "#4C72B0", "Rejected": "#DD8452"},
                     opacity=0.5, title=f"{x_feat} vs {y_feat}",
                     hover_data=["age_years"] if "age_years" in df.columns else None)
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    # ── Correlation heatmap ──
    st.subheader("Correlation Heatmap")
    corr = num_df.corr().round(2)
    fig  = px.imshow(corr, text_auto=True, aspect="auto",
                     color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                     title="Feature Correlation Matrix")
    fig.update_layout(height=600)
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    # ── Top features correlated with target ──
    st.subheader("Top Features Correlated with Acceptance")
    corr_target = (
        num_df.corr()[TARGET_COL]
        .drop(TARGET_COL)
        .sort_values(key=abs, ascending=False)
        .head(10)
        .reset_index()
    )
    corr_target.columns = ["Feature", "Correlation"]
    corr_target["Color"] = corr_target["Correlation"].apply(lambda v: "Positive" if v > 0 else "Negative")
    fig = px.bar(corr_target, x="Correlation", y="Feature", orientation="h",
                 color="Color",
                 color_discrete_map={"Positive": "#4C72B0", "Negative": "#DD8452"},
                 title="Feature Correlation with Placement Status",
                 text="Correlation")
    fig.update_traces(texttemplate="%{text:.2f}", textposition="outside")
    fig.update_layout(yaxis={"categoryorder": "total ascending"}, showlegend=False)
    st.plotly_chart(fig, use_container_width=True)


# ── Page 3: Predict ───────────────────────────────────────────────────────────

elif page == "Predict":
    st.title("🎯 Job Offer Acceptance Predictor")

    model = load_model()
    if model is None:
        st.warning("Model not found. Run `python src/06_ml_modeling.py` first.")
        st.stop()

    df = load_candidates()
    if df is None or df.empty:
        st.error("Cannot load data from MySQL.")
        st.stop()

    scaler, encoders, col_order = load_artifacts()

    st.markdown("Fill in the candidate details to predict job offer acceptance probability.")

    feature_cols = [c for c in df.columns if c not in (TARGET_COL, "id")]
    num_cols = df[feature_cols].select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = df[feature_cols].select_dtypes(exclude=[np.number]).columns.tolist()

    input_values = {}

    with st.form("prediction_form"):
        st.subheader("Candidate Profile")

        if cat_cols:
            st.markdown("**Categorical Features**")
            cat_grid = st.columns(min(3, len(cat_cols)))
            for i, col in enumerate(cat_cols):
                unique_vals = sorted(df[col].dropna().unique().tolist())
                input_values[col] = cat_grid[i % 3].selectbox(col, unique_vals)

        if num_cols:
            st.markdown("**Numerical Features**")
            num_grid = st.columns(min(3, len(num_cols)))
            for i, col in enumerate(num_cols):
                col_min  = float(df[col].min())
                col_max  = float(df[col].max())
                col_mean = float(df[col].mean())
                input_values[col] = num_grid[i % 3].number_input(
                    col, min_value=col_min, max_value=col_max,
                    value=col_mean, step=round((col_max - col_min) / 100, 2)
                )

        submitted = st.form_submit_button("Predict", use_container_width=True)

    if submitted:
        try:
            input_df = pd.DataFrame([input_values])

            for col in cat_cols:
                if col in encoders:
                    le  = encoders[col]
                    val = str(input_df[col].iloc[0])
                    input_df[col] = le.transform([val if val in le.classes_ else le.classes_[0]])
                else:
                    input_df[col] = 0

            if col_order:
                for c in col_order:
                    if c not in input_df.columns:
                        input_df[c] = 0
                input_df = input_df[col_order]

            if scaler and num_cols and col_order:
                num_idx = [col_order.index(c) for c in num_cols if c in col_order]
                X = input_df.values.astype(float)
                X[:, num_idx] = scaler.transform(X[:, num_idx])
                X_final = X
            else:
                X_final = input_df.values.astype(float)

            prediction  = model.predict(X_final)[0]
            probability = model.predict_proba(X_final)[0][1] if hasattr(model, "predict_proba") else float(prediction)

            st.markdown("---")
            c1, c2 = st.columns(2)
            if prediction == 1:
                c1.success("### ✅ Prediction: ACCEPTED")
            else:
                c1.error("### ❌ Prediction: REJECTED")
            c2.metric("Acceptance Probability", f"{probability:.1%}")

            # Gauge chart
            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=round(probability * 100, 1),
                number={"suffix": "%"},
                title={"text": "Acceptance Probability"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": "#4C72B0"},
                    "steps": [
                        {"range": [0, 40],  "color": "#ffcccc"},
                        {"range": [40, 70], "color": "#fff3cc"},
                        {"range": [70, 100],"color": "#ccffcc"},
                    ],
                    "threshold": {"line": {"color": "black", "width": 3}, "value": 50}
                }
            ))
            fig.update_layout(height=300)
            st.plotly_chart(fig, use_container_width=True)

            # Save to MySQL
            conn = get_connection()
            if conn:
                try:
                    cursor = conn.cursor()
                    cursor.execute(
                        "INSERT INTO predictions (model_name, prediction, probability) VALUES (%s, %s, %s)",
                        ("Random Forest", int(prediction), round(float(probability), 4))
                    )
                    conn.commit()
                    cursor.close()
                    st.caption("Prediction saved to MySQL predictions table.")
                except Exception:
                    pass

        except Exception as e:
            st.error(f"Prediction error: {e}")
            st.exception(e)


# ── Page 4: Model Performance ─────────────────────────────────────────────────

elif page == "Model Performance":
    st.title("🏆 Model Performance Comparison")

    metrics_df = load_metrics()
    if metrics_df is None:
        st.warning("Model metrics not found. Run `python src/06_ml_modeling.py` first.")
        st.stop()

    st.subheader("Metrics Table")
    st.dataframe(
        metrics_df.style.highlight_max(
            subset=["Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"],
            color="#c6efce"
        ),
        use_container_width=True
    )

    st.subheader("Interactive Performance Bar Chart")
    metric_cols = [c for c in ["Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"] if c in metrics_df.columns]
    melted = metrics_df.melt(id_vars="Model", value_vars=metric_cols,
                              var_name="Metric", value_name="Score")
    fig = px.bar(melted, x="Metric", y="Score", color="Model", barmode="group",
                 text="Score", title="Model Comparison by Metric",
                 color_discrete_sequence=px.colors.qualitative.Set2)
    fig.update_traces(texttemplate="%{text:.3f}", textposition="outside")
    fig.update_layout(yaxis_range=[0, 1.15], uniformtext_minsize=8)
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Radar Chart")
    fig = go.Figure()
    for _, row in metrics_df.iterrows():
        vals = [row[m] for m in metric_cols]
        fig.add_trace(go.Scatterpolar(
            r=vals + [vals[0]],
            theta=metric_cols + [metric_cols[0]],
            fill="toself",
            name=row["Model"]
        ))
    fig.update_layout(polar={"radialaxis": {"visible": True, "range": [0, 1]}},
                      title="Model Radar Comparison")
    st.plotly_chart(fig, use_container_width=True)

    best_name = metrics_df.iloc[0]["Model"]
    st.success(f"Best model: **{best_name}** — ROC-AUC: {metrics_df.iloc[0]['ROC-AUC']}")


# ── Page 5: Predictions Log ───────────────────────────────────────────────────

elif page == "Predictions Log":
    st.title("📋 Predictions Log")
    st.markdown("All predictions made via the dashboard, stored in MySQL.")

    log = load_predictions_log()
    if log is None or log.empty:
        st.info("No predictions yet. Go to the **Predict** page to make one.")
    else:
        totals = run_query("SELECT COUNT(*) AS total, SUM(prediction) AS accepted FROM predictions")
        if totals is not None:
            total   = int(totals.iloc[0]["total"])
            acc_cnt = int(totals.iloc[0]["accepted"])
            c1, c2, c3 = st.columns(3)
            c1.metric("Total Predictions",   f"{total:,}")
            c2.metric("Predicted Accepted",  f"{acc_cnt:,}")
            c3.metric("Predicted Rejected",  f"{total - acc_cnt:,}")

        st.dataframe(log, use_container_width=True)

        if "prediction" in log.columns:
            log["Outcome"] = log["prediction"].map({0: "Rejected", 1: "Accepted"})
            fig = px.pie(log, names="Outcome", title="Prediction Distribution",
                         color="Outcome",
                         color_discrete_map={"Accepted": "#4C72B0", "Rejected": "#DD8452"},
                         hole=0.4)
            st.plotly_chart(fig, use_container_width=True)
