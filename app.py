import streamlit as st
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import io, base64, textwrap, datetime

from sklearn.model_selection import train_test_split, learning_curve
from sklearn.metrics import accuracy_score, classification_report

from utils import get_dataset, plot_decision_boundary, plot_bias_variance, DATASET_DESCRIPTIONS
from model import get_model, get_all_classifiers
from analysis import (
    analyze_data, plot_regression, get_regression_metrics,
    plot_regression_fit, plot_regularisation_comparison, plot_model_comparison
)

# ─── PAGE CONFIG ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ML Learning System Simulator",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── GLOBAL STYLE ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Nunito:wght@400;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'Nunito', sans-serif !important; font-size: 17px !important; }
section[data-testid="stSidebar"] * { font-size: 15px !important; }
section[data-testid="stSidebar"] label { font-size: 15px !important; font-weight: 700 !important; }
p, li, span { font-size: 16px !important; line-height: 1.75 !important; }
h1 { font-size: 2.6rem !important; } h2 { font-size: 2rem !important; } h3 { font-size: 1.5rem !important; }
.main-title { font-size: 2.6rem !important; font-weight: 800; background: linear-gradient(135deg, #1565C0, #42A5F5); -webkit-background-clip: text; -webkit-text-fill-color: transparent; margin-bottom: 0; line-height: 1.2 !important; }
.subtitle { color: #455A64; font-size: 1.15rem !important; margin-top: 6px; margin-bottom: 20px; font-weight: 500; }
.metric-card { background: linear-gradient(135deg, #E3F2FD, #BBDEFB); border-left: 6px solid #1565C0; border-radius: 12px; padding: 18px 22px; margin: 8px 0; }
.metric-card h2 { color: #0D47A1; margin: 0 0 4px 0; font-size: 2rem !important; font-weight: 800; }
.metric-card p { margin: 0; color: #37474F; font-size: 1rem !important; font-weight: 600; }
.info-card { background: #F4F6F8; border: 1px solid #CFD8DC; border-radius: 10px; padding: 16px 20px; margin: 8px 0; font-size: 1rem !important; color: #263238; line-height: 1.8 !important; }
.section-header { font-size: 1.45rem !important; font-weight: 800; color: #0D47A1; border-bottom: 3px solid #90CAF9; padding-bottom: 8px; margin-top: 36px; margin-bottom: 14px; }
.tooltip-box { background: #FFFDE7; border-left: 5px solid #FBC02D; border-radius: 8px; padding: 12px 16px; font-size: 0.95rem !important; color: #3E2723; margin: 6px 0 14px 0; line-height: 1.7 !important; }
.compare-box { background: linear-gradient(135deg, #E8F5E9, #C8E6C9); border-left: 6px solid #2E7D32; border-radius: 12px; padding: 18px 22px; margin: 10px 0; font-size: 1rem !important; color: #1B5E20; line-height: 1.8 !important; }
.step-card { background: white; border: 2px solid #BBDEFB; border-radius: 14px; padding: 24px 20px; text-align: center; box-shadow: 0 2px 8px rgba(0,0,0,0.07); }
.step-card h3 { color: #1565C0; font-size: 1.2rem !important; margin-bottom: 10px; }
.step-card p { color: #546E7A; font-size: 1rem !important; }
.stButton > button { font-size: 1rem !important; font-weight: 700 !important; padding: 10px 20px !important; }
.dataframe td, .dataframe th { font-size: 15px !important; }
</style>
""", unsafe_allow_html=True)

# ─── SESSION STATE ─────────────────────────────────────────────────────────────
if "ran" not in st.session_state:
    st.session_state.ran = False

# ─── TITLE ─────────────────────────────────────────────────────────────────────
st.markdown('<p class="main-title">🧠 ML Learning System Simulator</p>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">Design, train, and evaluate machine learning models — explore bias-variance tradeoff, regularisation, learning curves, and model comparison.</p>', unsafe_allow_html=True)
st.markdown("---")

# ─── SIDEBAR ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Model Controls")
    st.markdown("---")

    dataset = st.selectbox(
        "📦 Dataset",
        ["-- Select Dataset --", "Moons", "Blobs", "Classification", "Regression"],
        help="Choose the synthetic dataset."
    )
    if dataset != "-- Select Dataset --":
        st.markdown(f'<div class="info-card">📖 {DATASET_DESCRIPTIONS.get(dataset, "")}</div>', unsafe_allow_html=True)

    st.markdown("---")
    model_name = st.selectbox(
        "🤖 Model",
        ["-- Select Model --", "Logistic Regression", "KNN", "SVM",
         "Polynomial Regression", "Ridge Regression", "Lasso Regression"],
        help="Select the learning algorithm."
    )

    st.markdown("---")
    st.markdown("### 🎛️ Hyperparameters")

    n_samples = st.slider("🔢 Training Size (samples)", 50, 600, 300, step=25,
        help="More samples = lower variance, better generalisation.")
    st.markdown('<div class="tooltip-box">💡 <b>Training Size:</b> More data reduces overfitting. Too little data causes high variance.</div>', unsafe_allow_html=True)

    noise = st.slider("📡 Noise Level", 0.0, 1.0, 0.2, step=0.05,
        help="How much random noise is added to the dataset.")

    degree = st.slider("📐 Polynomial Degree / Tree Depth", 1, 10, 2,
        help="Higher = more complex model = more expressive hypothesis space.")
    st.markdown('<div class="tooltip-box">💡 <b>Degree/Depth:</b> Higher complexity reduces bias but increases variance. Watch the tradeoff chart!</div>', unsafe_allow_html=True)

    k = st.slider("👥 K (Neighbours for KNN)", 1, 20, 5,
        help="K=1 overfits; large K underfits.")

    C = st.slider("⚖️ C — SVM / Logistic Reg", 0.01, 20.0, 1.0,
        help="Higher C = less regularisation = tighter boundary.")
    st.markdown('<div class="tooltip-box">💡 <b>C parameter:</b> Low C → strong regularisation → simpler, smoother boundary.</div>', unsafe_allow_html=True)

    alpha = st.slider("🔒 Alpha — Ridge / Lasso", 0.001, 10.0, 1.0, step=0.05,
        help="Higher alpha = stronger regularisation. Lasso can zero out features.")
    st.markdown('<div class="tooltip-box">💡 <b>Alpha:</b> Ridge (L2) shrinks all coefficients. Lasso (L1) can eliminate features entirely.</div>', unsafe_allow_html=True)

    st.markdown("---")

    run = st.button("🚀 Run Simulation", type="primary", use_container_width=True)

    # ── RESET BUTTON ──────────────────────────────────────────────────────────
    if st.button("🔄 Reset", use_container_width=True):
        st.session_state.ran = False
        st.rerun()

# ─── LANDING PAGE ──────────────────────────────────────────────────────────────
if run:
    st.session_state.ran = True

if not st.session_state.ran:
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("""<div class="step-card"><h3>📦 Step 1 — Choose Dataset</h3>
        <p>Select a synthetic dataset from the sidebar. Each tests different model capabilities.</p></div>""", unsafe_allow_html=True)
    with col2:
        st.markdown("""<div class="step-card"><h3>🤖 Step 2 — Pick Model & Tune</h3>
        <p>Select a model and adjust sliders for complexity, regularisation and training size.</p></div>""", unsafe_allow_html=True)
    with col3:
        st.markdown("""<div class="step-card"><h3>📈 Step 3 — Run & Explore</h3>
        <p>Click <b>Run Simulation</b> to see accuracy, bias-variance tradeoff, learning curves and more.</p></div>""", unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)
    st.info("👈 Select a Dataset and Model from the sidebar, then click **Run Simulation**.")
    st.stop()

if dataset == "-- Select Dataset --" or model_name == "-- Select Model --":
    st.warning("⚠️ Please select both a Dataset and a Model from the sidebar.")
    st.stop()

is_regression = model_name in ["Polynomial Regression", "Ridge Regression", "Lasso Regression"] or dataset == "Regression"

# ─── DATA & MODEL ──────────────────────────────────────────────────────────────
X, y = get_dataset(dataset, noise, n_samples)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)
model = get_model(model_name, k=k, C=C, degree=degree, alpha=alpha)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# ─── CONFIG SUMMARY ────────────────────────────────────────────────────────────
c1, c2, c3 = st.columns(3)
c1.markdown(f'<div class="info-card">📦 <b>Dataset:</b> {dataset}<br>🔢 <b>Samples:</b> {n_samples} (Train: {int(n_samples*0.75)} / Test: {int(n_samples*0.25)})</div>', unsafe_allow_html=True)
c2.markdown(f'<div class="info-card">🤖 <b>Model:</b> {model_name}<br>📐 Degree: {degree} | K: {k} | C: {C}</div>', unsafe_allow_html=True)
c3.markdown(f'<div class="info-card">🔒 <b>Alpha (Regularisation):</b> {alpha}<br>📡 <b>Noise:</b> {noise}</div>', unsafe_allow_html=True)
st.markdown("---")

# Helper: fig → PNG bytes
def fig_to_bytes(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=120, bbox_inches="tight")
    buf.seek(0)
    return buf.read()

# Collect figures for PDF
pdf_figures = {}   # label -> PNG bytes
pdf_texts   = {}   # label -> str

# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 1 — PERFORMANCE
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown('<div class="section-header">🎯 Model Performance</div>', unsafe_allow_html=True)

perf_lines = []
if is_regression:
    metrics = get_regression_metrics(y_test, y_pred)
    cols = st.columns(4)
    for col, (nm, vm) in zip(cols, metrics.items()):
        col.markdown(f'<div class="metric-card"><h2>{vm}</h2><p>{nm}</p></div>', unsafe_allow_html=True)
    perf_lines = [f"{nm}: {vm}" for nm, vm in metrics.items()]
else:
    acc = accuracy_score(y_test, y_pred)
    train_acc = accuracy_score(y_train, model.predict(X_train))
    gap = train_acc - acc
    diagnosis = "Well Fitted" if gap < 0.05 else ("Overfitting" if gap > 0.15 else "Slight Overfit")
    m1, m2, m3 = st.columns(3)
    m1.markdown(f'<div class="metric-card"><h2>✅ {acc:.3f}</h2><p>Test Accuracy</p></div>', unsafe_allow_html=True)
    m2.markdown(f'<div class="metric-card"><h2>🏋️ {train_acc:.3f}</h2><p>Train Accuracy</p></div>', unsafe_allow_html=True)
    m3.markdown(f'<div class="metric-card"><h2>{diagnosis}</h2><p>Train-Test Gap: {gap:.3f}</p></div>', unsafe_allow_html=True)
    perf_lines = [f"Test Accuracy: {acc:.4f}", f"Train Accuracy: {train_acc:.4f}",
                  f"Train-Test Gap: {gap:.4f}", f"Diagnosis: {diagnosis}"]
    with st.expander("📋 View Full Classification Report (Precision / Recall / F1)"):
        report = classification_report(y_test, y_pred, output_dict=True)
        st.dataframe(pd.DataFrame(report).T.round(3), use_container_width=True)

pdf_texts["Model Performance"] = "\n".join(perf_lines)
st.markdown("---")

# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 2 — DECISION BOUNDARY / REGRESSION FIT
# ═══════════════════════════════════════════════════════════════════════════════
if not is_regression and X.shape[1] == 2:
    st.markdown('<div class="section-header">🧠 Decision Boundary & Dataset</div>', unsafe_allow_html=True)
    col_db, col_sc = st.columns(2)
    with col_db:
        fig_db = plot_decision_boundary(X, y, model, title=f"{model_name} — Decision Boundary")
        if fig_db:
            st.pyplot(fig_db)
            pdf_figures["Decision Boundary"] = fig_to_bytes(fig_db)
        else:
            st.info("Decision boundary not available for this configuration.")
    with col_sc:
        fig_sc_m = plt.figure(figsize=(7, 4))
        ax_sc = fig_sc_m.add_subplot(111)
        colors = ["#2196F3", "#F44336"]
        for cls in np.unique(y):
            mask = y == cls
            ax_sc.scatter(X[mask, 0], X[mask, 1], label=f"Class {cls}", s=30,
                          edgecolors="k", linewidths=0.4, color=colors[int(cls) % 2])
        ax_sc.set_title("Dataset Scatter Plot", fontsize=12, fontweight="bold")
        ax_sc.set_xlabel("Feature 1"); ax_sc.set_ylabel("Feature 2")
        ax_sc.legend(); ax_sc.grid(True, alpha=0.2); fig_sc_m.tight_layout()
        st.pyplot(fig_sc_m)
        pdf_figures["Dataset Scatter"] = fig_to_bytes(fig_sc_m)
        plt.close(fig_sc_m)
    st.markdown("---")

elif is_regression and X.shape[1] == 1:
    st.markdown('<div class="section-header">📉 Regression Fit</div>', unsafe_allow_html=True)
    fig_rf = plot_regression_fit(X_test.ravel(), y_test, y_pred, title=f"{model_name} — Fit")
    st.pyplot(fig_rf)
    pdf_figures["Regression Fit"] = fig_to_bytes(fig_rf)
    plt.close(fig_rf)
    st.markdown("---")

# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 3 — BIAS-VARIANCE TRADEOFF
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown('<div class="section-header">⚖️ Bias-Variance Tradeoff</div>', unsafe_allow_html=True)
st.markdown("""
<div class="info-card">
📖 <b>What this shows:</b> As model complexity increases, training error drops continuously
but test error first falls then rises again. The gap between the two lines is the <b>variance</b>.
The green dashed line marks the <b>sweet spot</b> — best test accuracy. <br>
<b>Left zone (blue) = High Bias / Underfitting</b> — model too simple. &nbsp;
<b>Right zone (red) = High Variance / Overfitting</b> — model memorises noise.
</div>
""", unsafe_allow_html=True)

bv_col1, bv_col2 = st.columns([3, 1])
with bv_col1:
    try:
        if model_name == "KNN":
            k_range = list(range(1, 21))
            def model_fn_bv(kv):
                from sklearn.neighbors import KNeighborsClassifier
                return KNeighborsClassifier(n_neighbors=kv)
            fig_bv = plot_bias_variance(X, y, model_fn_bv, k_range, "K Neighbours (lower K = more complex)")
        else:
            deg_range = list(range(1, 11))
            def model_fn_bv(d):
                return get_model("Polynomial Regression", k=k, C=C, degree=d, alpha=alpha)
            fig_bv = plot_bias_variance(X, y, model_fn_bv, deg_range, "Polynomial Degree (proxy for complexity)")
        st.pyplot(fig_bv)
        pdf_figures["Bias-Variance Tradeoff"] = fig_to_bytes(fig_bv)
        plt.close(fig_bv)
    except Exception as e:
        st.warning(f"Bias-variance plot unavailable: {e}")

with bv_col2:
    st.markdown("""
    <div class="info-card">
    <b>🔵 Underfitting</b><br>High Bias region.<br>Both errors high.<br>Model too simple.<br><br>
    <b>🟢 Sweet Spot</b><br>Lowest test error.<br>Best generalisation.<br><br>
    <b>🔴 Overfitting</b><br>High Variance.<br>Low train error,<br>high test error.
    </div>
    """, unsafe_allow_html=True)

st.markdown("---")

# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 4 — LEARNING CURVES
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown('<div class="section-header">📈 Learning Curves</div>', unsafe_allow_html=True)
st.markdown("""
<div class="info-card">
📖 <b>What this shows:</b> How performance changes as more training data is added.
<b>Converging lines</b> → more data won't help (high bias — try a more complex model).
<b>Large gap on right</b> → overfitting (high variance — try more data or stronger regularisation).
Shaded bands show ±1 standard deviation across 5-fold cross-validation.
</div>
""", unsafe_allow_html=True)

try:
    train_sizes_abs, train_scores, test_scores = learning_curve(
        model, X, y, cv=5,
        train_sizes=np.linspace(0.1, 1.0, 8),
        scoring='accuracy' if not is_regression else 'r2'
    )
    tr_mean = train_scores.mean(axis=1)
    te_mean = test_scores.mean(axis=1)
    tr_std  = train_scores.std(axis=1)
    te_std  = test_scores.std(axis=1)

    # Matplotlib version for PDF
    fig_lc_m, ax_lc = plt.subplots(figsize=(8, 4))
    ax_lc.plot(train_sizes_abs, tr_mean, 'o-', color='#1565C0', label='Train Score', linewidth=2)
    ax_lc.plot(train_sizes_abs, te_mean, 's-', color='#D32F2F', label='CV Test Score', linewidth=2)
    ax_lc.fill_between(train_sizes_abs, tr_mean - tr_std, tr_mean + tr_std, alpha=0.12, color='#1565C0')
    ax_lc.fill_between(train_sizes_abs, te_mean - te_std, te_mean + te_std, alpha=0.10, color='#D32F2F')
    ax_lc.set_xlabel("Training Samples"); ax_lc.set_ylabel("Score")
    ax_lc.set_title("Learning Curve — Score vs Training Size", fontweight='bold')
    ax_lc.legend(); ax_lc.grid(True, alpha=0.3); fig_lc_m.tight_layout()
    pdf_figures["Learning Curve"] = fig_to_bytes(fig_lc_m)
    plt.close(fig_lc_m)

    # Interactive Plotly version for display
    fig_lc = go.Figure()
    fig_lc.add_trace(go.Scatter(x=train_sizes_abs, y=tr_mean, name='Train Score',
        line=dict(color='#1565C0', width=3), mode='lines+markers', marker=dict(size=9)))
    fig_lc.add_trace(go.Scatter(x=train_sizes_abs, y=te_mean, name='CV Test Score',
        line=dict(color='#D32F2F', width=3), mode='lines+markers', marker=dict(size=9)))
    fig_lc.add_trace(go.Scatter(
        x=np.concatenate([train_sizes_abs, train_sizes_abs[::-1]]),
        y=np.concatenate([tr_mean + tr_std, (tr_mean - tr_std)[::-1]]),
        fill='toself', fillcolor='rgba(21,101,192,0.12)', line=dict(color='rgba(0,0,0,0)'), showlegend=False))
    fig_lc.add_trace(go.Scatter(
        x=np.concatenate([train_sizes_abs, train_sizes_abs[::-1]]),
        y=np.concatenate([te_mean + te_std, (te_mean - te_std)[::-1]]),
        fill='toself', fillcolor='rgba(211,47,47,0.10)', line=dict(color='rgba(0,0,0,0)'), showlegend=False))
    fig_lc.update_layout(
        title=dict(text="Learning Curve — Score vs Training Size", font=dict(size=16)),
        xaxis_title="Training Samples", yaxis_title="Score", height=420,
        font=dict(size=14), legend=dict(x=0.65, y=0.1),
        plot_bgcolor='white', paper_bgcolor='white',
        xaxis=dict(showgrid=True, gridcolor='#ECEFF1'),
        yaxis=dict(showgrid=True, gridcolor='#ECEFF1'))
    st.plotly_chart(fig_lc, use_container_width=True)
except Exception as e:
    st.warning(f"Learning curve unavailable: {e}")

st.markdown("---")

# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 5 — L1 vs L2 REGULARISATION
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown('<div class="section-header">🔒 L1 vs L2 Regularisation Comparison</div>', unsafe_allow_html=True)
st.markdown("""
<div class="info-card">
📖 <b>Ridge (L2 regularisation):</b> Penalises the <i>square</i> of coefficients.
Shrinks all coefficients towards zero but keeps all features active in the model.<br><br>
📖 <b>Lasso (L1 regularisation):</b> Penalises the <i>absolute value</i> of coefficients.
Can shrink some coefficients to <b>exactly zero</b> — automatically removes irrelevant features (feature selection).<br><br>
The chart shows how total coefficient magnitude shrinks as alpha (regularisation strength) increases.
A steeper drop = that method shrinks coefficients faster.
</div>
""", unsafe_allow_html=True)

try:
    alpha_range = np.logspace(-3, 1, 30)
    fig_reg = plot_regularisation_comparison(X_train, y_train, alpha_range)
    st.pyplot(fig_reg)
    pdf_figures["L1 vs L2 Regularisation"] = fig_to_bytes(fig_reg)
    plt.close(fig_reg)
except Exception as e:
    st.info(f"Regularisation comparison not applicable: {e}")

st.markdown("---")

# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 6 — MODEL COMPARISON
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown('<div class="section-header">📊 Model Comparison Panel</div>', unsafe_allow_html=True)

if not is_regression:
    if st.button("⚡ Run Model Comparison Now", use_container_width=True):
        classifiers = get_all_classifiers(k=k, C=C)
        comparison_results = {}
        prog = st.progress(0, text="Training models...")
        status = st.empty()
        for i, (cname, clf) in enumerate(classifiers.items()):
            status.info(f"⏳ Training {cname}...")
            try:
                clf.fit(X_train, y_train)
                comparison_results[cname] = accuracy_score(y_test, clf.predict(X_test))
            except Exception:
                comparison_results[cname] = 0.0
            prog.progress((i + 1) / len(classifiers), text=f"✅ Done: {cname}")
        prog.empty(); status.empty()

        fig_cmp = plot_model_comparison(comparison_results)
        st.pyplot(fig_cmp)
        pdf_figures["Model Comparison"] = fig_to_bytes(fig_cmp)
        plt.close(fig_cmp)

        best  = max(comparison_results, key=comparison_results.get)
        worst = min(comparison_results, key=comparison_results.get)
        st.success(f"🏆 Best model on **{dataset}**: **{best}** — Accuracy: **{comparison_results[best]:.3f}**")
        st.info(f"📉 Weakest model: **{worst}** — Accuracy: **{comparison_results[worst]:.3f}**")
        df_cmp = pd.DataFrame(list(comparison_results.items()), columns=["Model", "Test Accuracy"])
        df_cmp = df_cmp.sort_values("Test Accuracy", ascending=False).reset_index(drop=True)
        st.dataframe(df_cmp, use_container_width=True)
        pdf_texts["Model Comparison"] = df_cmp.to_string(index=False)
else:
    st.info("ℹ️ Model Comparison only works for classification datasets (Moons, Blobs, Classification).")

st.markdown("---")

# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 7 — STATISTICAL ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown('<div class="section-header">📊 Statistical Analysis</div>', unsafe_allow_html=True)

df_stat, result = analyze_data(X)
if not result.empty:
    st.dataframe(result, use_container_width=True)
    pdf_texts["Statistical Analysis"] = result.to_string(index=False)
    fig_stat = plot_regression(df_stat)
    if fig_stat:
        col_s1, col_s2 = st.columns([1, 1])
        with col_s1:
            st.pyplot(fig_stat)
            pdf_figures["Statistical Regression Line"] = fig_to_bytes(fig_stat)
            plt.close(fig_stat)
        with col_s2:
            st.markdown("""
            <div class="info-card">
            <b>📖 How to Read This:</b><br><br>
            • <b>Correlation:</b> How linearly related are the two features? Ranges from -1 to +1.<br><br>
            • <b>Effect Size:</b> Weak (|r| &lt; 0.3), Moderate (0.3–0.5), Strong (&gt; 0.5)<br><br>
            • <b>p-value:</b> Below 0.05 = statistically significant correlation<br><br>
            • <b>Regression Line:</b> Best straight line fit between the two features
            </div>
            """, unsafe_allow_html=True)
else:
    st.info("Statistical analysis requires at least 2 features.")

st.markdown("---")

# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 8 — PDF REPORT DOWNLOAD
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown('<div class="section-header">📥 Download Full Report (PDF)</div>', unsafe_allow_html=True)
st.markdown("""
<div class="info-card">
📄 Generate a complete PDF report containing all charts (Decision Boundary, Learning Curve,
Bias-Variance Tradeoff, Regularisation Comparison, Statistical Analysis) plus your configuration
and performance metrics — ready to save or share.
</div>
""", unsafe_allow_html=True)

def build_pdf(config_dict, perf_text_dict, figures_dict, extra_texts_dict):
    from reportlab.lib.pagesizes import A4
    from reportlab.lib import colors
    from reportlab.lib.units import cm
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.platypus import (
        SimpleDocTemplate, Paragraph, Spacer, Image as RLImage,
        Table, TableStyle, HRFlowable, PageBreak
    )
    from reportlab.lib.enums import TA_CENTER, TA_LEFT

    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4,
        rightMargin=2*cm, leftMargin=2*cm, topMargin=2*cm, bottomMargin=2*cm)

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("title", parent=styles["Title"],
        fontSize=22, textColor=colors.HexColor("#0D47A1"),
        spaceAfter=6, alignment=TA_CENTER)
    sub_style = ParagraphStyle("sub", parent=styles["Normal"],
        fontSize=11, textColor=colors.HexColor("#455A64"),
        spaceAfter=14, alignment=TA_CENTER)
    h2_style = ParagraphStyle("h2", parent=styles["Heading2"],
        fontSize=14, textColor=colors.HexColor("#0D47A1"),
        spaceBefore=16, spaceAfter=6,
        borderPad=4, borderColor=colors.HexColor("#90CAF9"),
        borderWidth=0, leading=18)
    body_style = ParagraphStyle("body", parent=styles["Normal"],
        fontSize=10, leading=16, textColor=colors.HexColor("#263238"))
    mono_style = ParagraphStyle("mono", parent=styles["Code"],
        fontSize=9, leading=14, textColor=colors.HexColor("#212121"),
        backColor=colors.HexColor("#F5F5F5"), borderPad=6)

    story = []

    # Cover
    story.append(Spacer(1, 1*cm))
    story.append(Paragraph("🧠 ML Learning System Simulator", title_style))
    story.append(Paragraph("Full Simulation Report", sub_style))
    story.append(Paragraph(f"Generated: {datetime.datetime.now().strftime('%d %B %Y  %H:%M')}", sub_style))
    story.append(HRFlowable(width="100%", thickness=2, color=colors.HexColor("#1565C0"), spaceAfter=14))

    # Configuration
    story.append(Paragraph("⚙️ Simulation Configuration", h2_style))
    story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#BBDEFB"), spaceAfter=8))
    tbl_data = [["Parameter", "Value"]] + [[k, str(v)] for k, v in config_dict.items()]
    tbl = Table(tbl_data, colWidths=[8*cm, 8*cm])
    tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1565C0")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 10),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor("#EEF2FF"), colors.white]),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CFD8DC")),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LEFTPADDING", (0, 0), (-1, -1), 10),
    ]))
    story.append(tbl)
    story.append(Spacer(1, 0.4*cm))

    # Performance
    story.append(Paragraph("🎯 Model Performance", h2_style))
    story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#BBDEFB"), spaceAfter=8))
    for line in perf_text_dict.get("Model Performance", "").split("\n"):
        if line.strip():
            story.append(Paragraph(f"• {line.strip()}", body_style))
    story.append(Spacer(1, 0.3*cm))

    # All charts
    chart_labels = [
        "Decision Boundary", "Dataset Scatter", "Regression Fit",
        "Bias-Variance Tradeoff", "Learning Curve",
        "L1 vs L2 Regularisation", "Statistical Regression Line", "Model Comparison"
    ]
    page_break_after = {"Bias-Variance Tradeoff", "Learning Curve"}

    for label in chart_labels:
        if label not in figures_dict:
            continue
        story.append(Paragraph(f"📊 {label}", h2_style))
        story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#BBDEFB"), spaceAfter=8))
        img_buf = io.BytesIO(figures_dict[label])
        img = RLImage(img_buf, width=16*cm, height=9*cm, kind='proportional')
        story.append(img)
        story.append(Spacer(1, 0.4*cm))
        if label in extra_texts_dict:
            story.append(Paragraph(extra_texts_dict[label].replace("\n", "<br/>"), mono_style))
        if label in page_break_after:
            story.append(PageBreak())

    # Statistical table
    if "Statistical Analysis" in extra_texts_dict:
        story.append(Paragraph("📊 Statistical Analysis Table", h2_style))
        story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#BBDEFB"), spaceAfter=8))
        story.append(Paragraph(extra_texts_dict["Statistical Analysis"].replace("\n", "<br/>"), mono_style))
        story.append(Spacer(1, 0.3*cm))

    # Model comparison table
    if "Model Comparison" in extra_texts_dict and "Model Comparison" in figures_dict:
        story.append(Paragraph(extra_texts_dict["Model Comparison"].replace("\n", "<br/>"), mono_style))

    # Footer
    story.append(Spacer(1, 0.8*cm))
    story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#90CAF9"), spaceAfter=6))
    story.append(Paragraph("ML Learning System Simulator · Built with Streamlit · scikit-learn · Plotly",
        ParagraphStyle("footer", parent=styles["Normal"],
            fontSize=9, textColor=colors.HexColor("#90A4AE"), alignment=TA_CENTER)))

    doc.build(story)
    buf.seek(0)
    return buf.read()

config_dict = {
    "Dataset": dataset,
    "Total Samples": n_samples,
    "Train Samples": int(n_samples * 0.75),
    "Test Samples": int(n_samples * 0.25),
    "Noise Level": noise,
    "Model": model_name,
    "Polynomial Degree / Tree Depth": degree,
    "K (Neighbours)": k,
    "C (SVM / Logistic)": C,
    "Alpha (Ridge / Lasso)": alpha,
    "Train/Test Split": "75% / 25%",
    "Cross-Validation": "5-fold",
}

col_pdf1, col_pdf2 = st.columns([1, 2])
with col_pdf1:
    if st.button("📄 Generate PDF Report", type="primary", use_container_width=True):
        with st.spinner("Building PDF — rendering all charts..."):
            try:
                pdf_bytes = build_pdf(config_dict, pdf_texts, pdf_figures, pdf_texts)
                st.session_state["pdf_bytes"] = pdf_bytes
                st.success("✅ PDF ready! Click Download below.")
            except Exception as e:
                st.error(f"PDF generation failed: {e}")

with col_pdf2:
    if "pdf_bytes" in st.session_state:
        st.download_button(
            label="📥 Download PDF Report",
            data=st.session_state["pdf_bytes"],
            file_name=f"ml_simulation_report_{datetime.datetime.now().strftime('%Y%m%d_%H%M')}.pdf",
            mime="application/pdf",
            use_container_width=True
        )

# ─── FOOTER ────────────────────────────────────────────────────────────────────
st.markdown("---")
st.success("✅ Simulation Complete — All sections rendered successfully.")
st.markdown("""
<div style="text-align:center; color:#90A4AE; font-size:0.95rem; padding:12px 0;">
    ML Learning System Simulator · Built with Streamlit · scikit-learn · Plotly
</div>
""", unsafe_allow_html=True)
