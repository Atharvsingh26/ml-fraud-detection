"""Streamlit dashboard for real-time and batch payment fraud detection.

Run locally:
    streamlit run app.py --server.port 8504
"""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.fraud import (
    CHANNELS,
    DEFAULT_THRESHOLD,
    MERCHANT_CATEGORIES,
    RISK_TIERS,
    SAMPLE_SCENARIOS,
    FraudDetectionEngine,
    ensure_dataset,
    to_csv_bytes,
    to_html_alert_report,
)

st.set_page_config(
    page_title="ML-Based Fraud Detection System",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .hero {
        background: linear-gradient(120deg, #0f172a 0%, #7f1d1d 55%, #b91c1c 100%);
        color: #ffffff;
        padding: 1.3rem 1.65rem;
        border-radius: 12px;
        margin-bottom: 1.1rem;
      }
      .hero h1 { margin: 0 0 0.25rem 0; font-size: 1.65rem; color: #ffffff; }
      .hero p { margin: 0; color: #fee2e2; font-size: 0.93rem; }
      .kpi-box {
        background: #ffffff;
        color: #0f172a;
        border: 1px solid #cbd5e1;
        border-top: 4px solid #b91c1c;
        border-radius: 10px;
        padding: 0.85rem 1rem;
        text-align: center;
      }
      .kpi-box.green { border-top-color: #059669; }
      .kpi-box.blue { border-top-color: #2563eb; }
      .kpi-box.amber { border-top-color: #d97706; }
      .kpi-box .kv { font-size: 1.45rem; font-weight: 700; color: #0f172a; }
      .kpi-box .kl { font-size: 0.78rem; color: #475569; margin-top: 0.2rem; font-weight: 600; }
      .decision-banner {
        border-radius: 8px;
        padding: 0.85rem 1.05rem;
        font-weight: 600;
        margin-bottom: 0.8rem;
      }
      .db-crit { background: #fee2e2; color: #991b1b; border-left: 5px solid #dc2626; }
      .db-high { background: #ffedd5; color: #9a3412; border-left: 5px solid #ea580c; }
      .db-med  { background: #fef3c7; color: #92400e; border-left: 5px solid #d97706; }
      .db-low  { background: #d1fae5; color: #065f46; border-left: 5px solid #059669; }
    </style>
    """,
    unsafe_allow_html=True,
)


def _kpi_card(value: str, label: str, accent: str = "") -> str:
    return f'<div class="kpi-box {accent}"><div class="kv">{value}</div><div class="kl">{label}</div></div>'


@st.cache_data(show_spinner=False)
def load_default_dataset() -> pd.DataFrame:
    return pd.read_csv(ensure_dataset())


@st.cache_resource(show_spinner="Training Random Forest, Logistic Regression, and Isolation Forest...")
def load_engine() -> FraudDetectionEngine:
    return FraudDetectionEngine(df=load_default_dataset(), random_state=42)


base_df = load_default_dataset()
engine = load_engine()

st.markdown(
    """
    <div class="hero">
      <h1>ML-Based Fraud Detection System</h1>
      <p>Payment Risk Analytics &bull; Random Forest, Logistic Regression, and Isolation Forest &bull; Real-Time Scoring &amp; Explainable Alerts</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("1. Detection Settings")
    model_names = list(engine.metrics.keys())
    active_model = st.selectbox(
        "Active Detection Model",
        options=model_names,
        index=model_names.index(engine.best_model_name),
        help=f"Default selection based on holdout PR-AUC: {engine.best_model_name}",
    )
    threshold = st.slider(
        "Alert Threshold (Risk Probability)",
        min_value=0.10,
        max_value=0.95,
        value=DEFAULT_THRESHOLD,
        step=0.05,
        help="Transactions scoring at or above this threshold are flagged as alerts.",
    )

    st.divider()
    st.header("2. Transaction Dataset")
    ds_mode = st.radio("Data Source", options=["Benchmark Dataset (5,000 rows)", "Upload Custom CSV"])
    active_df = base_df
    if ds_mode == "Upload Custom CSV":
        uploaded = st.file_uploader("Upload CSV with matching feature columns", type=["csv"])
        if uploaded is not None:
            try:
                candidate = pd.read_csv(uploaded)
                missing = [col for col in engine.feature_cols if col not in candidate.columns]
                if missing:
                    st.error(f"Missing required columns: {', '.join(missing)}")
                else:
                    active_df = candidate
                    st.success(f"Loaded {len(active_df):,} transactions.")
            except Exception as exc:
                st.error(f"Could not read CSV: {exc}")

    st.divider()
    si = engine.split_info
    st.caption(
        f"**Train / Test Split:** {si['train']:,} / {si['test']:,} (80/20 Stratified)\n\n"
        f"**Fraud Rate:** {si['fraud_total']} / {si['total']:,} ({si['fraud_total'] / si['total'] * 100:.2f}%)"
    )

scored_df = engine.score_dataframe(active_df, threshold=threshold, model_name=active_model)
active_metrics = engine.metrics[active_model]

tab_monitor, tab_sim, tab_eda, tab_eval = st.tabs(
    [
        "Live Fraud Monitor",
        "Real-Time Simulator",
        "Fraud Analytics & EDA",
        "Model Evaluation",
    ]
)

with tab_monitor:
    flagged_df = scored_df[scored_df["predicted_fraud"] == 1]
    total_tx = len(scored_df)
    flagged_cnt = len(flagged_df)
    flagged_rate = (flagged_cnt / total_tx * 100.0) if total_tx else 0.0
    protected_usd = float(flagged_df["amount_usd"].sum()) if flagged_cnt else 0.0

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.markdown(_kpi_card(f"{total_tx:,}", "Transactions Screened", "blue"), unsafe_allow_html=True)
    k2.markdown(_kpi_card(f"{flagged_cnt:,}", f"Flagged Alerts (>= {threshold * 100:.0f}%)"), unsafe_allow_html=True)
    k3.markdown(_kpi_card(f"{flagged_rate:.2f}%", "Alert Rate", "amber"), unsafe_allow_html=True)
    k4.markdown(_kpi_card(f"${protected_usd:,.0f}", "Flagged Exposure", "green"), unsafe_allow_html=True)
    k5.markdown(
        _kpi_card(f"{active_metrics.pr_auc:.3f} / {active_metrics.roc_auc:.3f}", "PR-AUC / ROC-AUC", "blue"),
        unsafe_allow_html=True,
    )

    st.markdown("")
    fc1, fc2, fc3 = st.columns([2, 1, 1])
    with fc1:
        selected_tiers = st.multiselect("Filter by Risk Tier", options=RISK_TIERS, default=RISK_TIERS[:2])
    with fc2:
        st.download_button(
            "Export Scored CSV",
            data=to_csv_bytes(scored_df),
            file_name="fraud_scored_transactions.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with fc3:
        html_report = to_html_alert_report(scored_df, engine.metrics, active_model, threshold)
        st.download_button(
            "Download HTML Alert Report",
            data=html_report.encode("utf-8"),
            file_name="fraud_alert_report.html",
            mime="text/html",
            use_container_width=True,
        )

    view_df = scored_df[scored_df["risk_tier"].isin(selected_tiers)] if selected_tiers else scored_df
    display_cols = [
        c
        for c in [
            "transaction_id",
            "timestamp",
            "amount_usd",
            "merchant_category",
            "channel",
            "distance_from_home_km",
            "tx_count_last_1h",
            "risk_score",
            "risk_tier",
            "is_fraud",
            "top_risk_reason",
        ]
        if c in view_df.columns
    ]
    st.dataframe(
        view_df[display_cols].head(250),
        use_container_width=True,
        hide_index=True,
        column_config={
            "amount_usd": st.column_config.NumberColumn("Amount ($)", format="$%.2f"),
            "risk_score": st.column_config.ProgressColumn("Risk Score", min_value=0, max_value=100, format="%.1f%%"),
            "distance_from_home_km": st.column_config.NumberColumn("Distance (km)", format="%.1f"),
            "tx_count_last_1h": st.column_config.NumberColumn("Tx/1h", format="%d"),
            "is_fraud": st.column_config.NumberColumn("Actual Label", format="%d"),
        },
    )

with tab_sim:
    st.subheader("Single-Transaction Risk Simulator")

    if "sim_tx" not in st.session_state:
        st.session_state.sim_tx = dict(SAMPLE_SCENARIOS["High-Velocity Online Attack"])

    preset_cols = st.columns(len(SAMPLE_SCENARIOS))
    for col, (label, values) in zip(preset_cols, SAMPLE_SCENARIOS.items()):
        if col.button(f"Preset: {label}", use_container_width=True):
            st.session_state.sim_tx = dict(values)
            st.rerun()

    stx = st.session_state.sim_tx
    in_c1, in_c2, in_c3 = st.columns(3)
    with in_c1:
        s_amt = st.number_input("Transaction Amount (USD)", 1.0, 10000.0, float(stx["amount_usd"]), 10.0)
        s_hour = st.slider("Hour of Day (0-23)", 0, 23, int(stx["hour_of_day"]))
        s_cat = st.selectbox(
            "Merchant Category",
            MERCHANT_CATEGORIES,
            index=MERCHANT_CATEGORIES.index(stx["merchant_category"]),
        )
        s_chan = st.selectbox("Payment Channel", CHANNELS, index=CHANNELS.index(stx["channel"]))
    with in_c2:
        s_dist = st.number_input("Distance from Home (km)", 0.0, 10000.0, float(stx["distance_from_home_km"]), 10.0)
        s_vel = st.slider("Transactions in Last 1 Hour", 1, 20, int(stx["tx_count_last_1h"]))
        s_ratio = st.slider("Amount vs. User Avg Ratio", 0.1, 12.0, float(stx["amount_vs_user_avg_ratio"]), 0.1)
    with in_c3:
        s_crisk = st.slider("Country Risk Score", 0.0, 1.0, float(stx["country_risk_score"]), 0.01)
        s_dtrust = st.slider("Device Trust Score", 0.0, 1.0, float(stx["device_trust_score"]), 0.01)
        s_cp = st.radio(
            "Card Present?",
            [1, 0],
            index=0 if stx["card_present"] == 1 else 1,
            format_func=lambda x: "Yes (In-Person)" if x == 1 else "No (CNP / Online)",
            horizontal=True,
        )

    live_tx = {
        "amount_usd": s_amt,
        "hour_of_day": s_hour,
        "merchant_category": s_cat,
        "channel": s_chan,
        "country_risk_score": s_crisk,
        "distance_from_home_km": s_dist,
        "tx_count_last_1h": s_vel,
        "amount_vs_user_avg_ratio": s_ratio,
        "card_present": s_cp,
        "device_trust_score": s_dtrust,
    }
    assessment = engine.score_transaction(live_tx, threshold=threshold, model_name=active_model)

    g_col, d_col = st.columns([1.1, 1.3])
    with g_col:
        if assessment.risk_score >= 80:
            gauge_color = "#dc2626"
        elif assessment.risk_score >= threshold * 100:
            gauge_color = "#ea580c"
        elif assessment.risk_score >= 25:
            gauge_color = "#d97706"
        else:
            gauge_color = "#059669"

        fig_gauge = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=assessment.risk_score,
                number={"suffix": "%", "font": {"size": 36}},
                title={"text": f"Risk Score ({active_model})"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": gauge_color},
                    "steps": [
                        {"range": [0, 25], "color": "#d1fae5"},
                        {"range": [25, 50], "color": "#fef3c7"},
                        {"range": [50, 80], "color": "#ffedd5"},
                        {"range": [80, 100], "color": "#fee2e2"},
                    ],
                    "threshold": {"line": {"color": "#0f172a", "width": 3}, "value": threshold * 100},
                },
            )
        )
        fig_gauge.update_layout(height=300, margin=dict(l=25, r=25, t=50, b=20))
        st.plotly_chart(fig_gauge, use_container_width=True)

    with d_col:
        banner_map = {"CRITICAL": "db-crit", "HIGH": "db-high", "MEDIUM": "db-med", "LOW": "db-low"}
        banner_cls = banner_map.get(assessment.risk_tier.split()[0], "db-med")
        st.markdown(
            f'<div class="decision-banner {banner_cls}">'
            f"{assessment.risk_tier} &mdash; {assessment.recommended_action}"
            "</div>",
            unsafe_allow_html=True,
        )
        st.markdown("**Per-Model Probability Breakdown**")
        model_scores_df = pd.DataFrame(
            [{"Model": name, "Probability (%)": score} for name, score in assessment.model_scores.items()]
        )
        st.dataframe(
            model_scores_df,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Probability (%)": st.column_config.ProgressColumn("Probability", min_value=0, max_value=100, format="%.1f%%")
            },
        )
        st.markdown("**Triggered Risk Factors**")
        for factor in assessment.risk_factors:
            st.markdown(f"- {factor}")

with tab_eda:
    st.subheader("Exploratory Fraud Pattern Analysis")
    eda_df = active_df.copy()
    has_label = "is_fraud" in eda_df.columns
    eda_df["Label"] = (
        eda_df["is_fraud"].map({0: "Legitimate", 1: "Fraud"})
        if has_label
        else scored_df["predicted_fraud"].map({0: "Predicted Legit", 1: "Flagged Fraud"})
    )
    color_map = {
        "Legitimate": "#2563eb",
        "Fraud": "#dc2626",
        "Predicted Legit": "#2563eb",
        "Flagged Fraud": "#dc2626",
    }

    e1, e2 = st.columns(2)
    with e1:
        fig_amt = px.histogram(
            eda_df,
            x="amount_usd",
            color="Label",
            nbins=35,
            barmode="overlay",
            opacity=0.7,
            title="Transaction Amount Distribution",
            color_discrete_map=color_map,
        )
        fig_amt.update_layout(height=340, margin=dict(l=30, r=20, t=50, b=35))
        st.plotly_chart(fig_amt, use_container_width=True)

    with e2:
        if has_label:
            hr_df = eda_df.groupby("hour_of_day")["is_fraud"].mean().mul(100).reset_index()
            hr_df.columns = ["Hour", "Fraud Rate (%)"]
            fig_hr = px.bar(
                hr_df,
                x="Hour",
                y="Fraud Rate (%)",
                title="Fraud Rate (%) by Hour of Day",
                color="Fraud Rate (%)",
                color_continuous_scale="Reds",
            )
            fig_hr.update_layout(height=340, margin=dict(l=30, r=20, t=50, b=35), coloraxis_showscale=False)
            st.plotly_chart(fig_hr, use_container_width=True)

    e3, e4 = st.columns(2)
    with e3:
        if has_label:
            cat_df = (
                eda_df.groupby("merchant_category")["is_fraud"]
                .mean()
                .mul(100)
                .sort_values(ascending=True)
                .reset_index()
            )
            cat_df.columns = ["Category", "Fraud Rate (%)"]
            fig_cat = px.bar(
                cat_df,
                x="Fraud Rate (%)",
                y="Category",
                orientation="h",
                title="Fraud Rate (%) by Merchant Category",
                color="Fraud Rate (%)",
                color_continuous_scale="Reds",
            )
            fig_cat.update_layout(height=340, margin=dict(l=30, r=20, t=50, b=35), coloraxis_showscale=False)
            st.plotly_chart(fig_cat, use_container_width=True)

    with e4:
        sample_sc = eda_df.sample(min(1200, len(eda_df)), random_state=42)
        fig_sc = px.scatter(
            sample_sc,
            x="distance_from_home_km",
            y="amount_usd",
            color="Label",
            opacity=0.65,
            title="Distance from Home vs. Transaction Amount",
            color_discrete_map=color_map,
        )
        fig_sc.update_layout(height=340, margin=dict(l=30, r=20, t=50, b=35))
        st.plotly_chart(fig_sc, use_container_width=True)

with tab_eval:
    st.subheader("Supervised vs. Unsupervised Model Comparison (80/20 Stratified Holdout)")
    eval_rows = [
        {
            "Model": f"{m.model_name} (Best)" if m.model_name == engine.best_model_name else m.model_name,
            "Type": m.model_type,
            "PR-AUC": m.pr_auc,
            "ROC-AUC": m.roc_auc,
            "F1 Score": m.f1,
            "Precision": m.precision,
            "Recall": m.recall,
            "Specificity": m.specificity,
            "Accuracy": m.accuracy,
            "5-Fold CV F1": f"{m.cv_f1_mean:.4f} +/- {m.cv_f1_std:.4f}" if m.cv_f1_mean is not None else "N/A",
        }
        for m in engine.metrics.values()
    ]
    st.dataframe(pd.DataFrame(eval_rows), use_container_width=True, hide_index=True)

    ev1, ev2 = st.columns(2)
    with ev1:
        fig_roc = go.Figure()
        for m in engine.metrics.values():
            fig_roc.add_trace(
                go.Scatter(x=m.fpr, y=m.tpr, mode="lines", name=f"{m.model_name} (AUC={m.roc_auc:.3f})", line=dict(width=2.5))
            )
        fig_roc.add_trace(
            go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random Baseline", line=dict(dash="dash", color="#94a3b8"))
        )
        fig_roc.update_layout(
            title="ROC Curve Comparison",
            xaxis_title="False Positive Rate",
            yaxis_title="True Positive Rate",
            height=350,
            margin=dict(l=30, r=20, t=50, b=35),
        )
        st.plotly_chart(fig_roc, use_container_width=True)

    with ev2:
        fig_pr = go.Figure()
        for m in engine.metrics.values():
            fig_pr.add_trace(
                go.Scatter(
                    x=m.pr_recall,
                    y=m.pr_precision,
                    mode="lines",
                    name=f"{m.model_name} (AP={m.pr_auc:.3f})",
                    line=dict(width=2.5),
                )
            )
        fig_pr.update_layout(
            title="Precision-Recall Curve",
            xaxis_title="Recall",
            yaxis_title="Precision",
            height=350,
            margin=dict(l=30, r=20, t=50, b=35),
        )
        st.plotly_chart(fig_pr, use_container_width=True)

    ev3, ev4 = st.columns(2)
    with ev3:
        cm = active_metrics.confusion_matrix
        fig_cm = go.Figure(
            data=go.Heatmap(
                z=cm,
                x=["Pred: Legit", "Pred: Fraud"],
                y=["Actual: Legit", "Actual: Fraud"],
                text=[[str(v) for v in row] for row in cm],
                texttemplate="%{text}",
                textfont={"size": 18},
                colorscale="Reds",
            )
        )
        fig_cm.update_layout(
            title=f"Confusion Matrix - {active_model}",
            height=330,
            yaxis=dict(autorange="reversed"),
            margin=dict(l=40, r=20, t=50, b=35),
        )
        st.plotly_chart(fig_cm, use_container_width=True)

    with ev4:
        imp_src = active_metrics.feature_importances or engine.metrics["Random Forest"].feature_importances
        imp_df = pd.DataFrame(list(imp_src.items())[:10], columns=["Feature", "Importance"]).sort_values(
            "Importance", ascending=True
        )
        fig_imp = px.bar(
            imp_df,
            x="Importance",
            y="Feature",
            orientation="h",
            title="Top 10 Feature Importances",
            color="Importance",
            color_continuous_scale="Reds",
        )
        fig_imp.update_layout(height=330, margin=dict(l=40, r=20, t=50, b=35), coloraxis_showscale=False)
        st.plotly_chart(fig_imp, use_container_width=True)
