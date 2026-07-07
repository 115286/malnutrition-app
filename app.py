# =============================================================
# 03 · Dynamic Nomogram / Interactive Risk Calculator (Figure 3 equivalent, built with Streamlit)
# Run:  first run 02_models.py to generate best_model.joblib, then in a terminal:
#         streamlit run 03_nomogram_app.py
# Deploy: free hosting at https://streamlit.io/cloud (similar to shinyapps.io)
# Requires: pip install streamlit scikit-learn joblib numpy pandas matplotlib
# =============================================================
import numpy as np, pandas as pd, joblib
import streamlit as st
import matplotlib.pyplot as plt

st.set_page_config(page_title="RT Malnutrition Risk Calculator", layout="wide")
bundle = joblib.load("best_model.joblib")
pipe, FEATURES, best_name = bundle["pipeline"], bundle["features"], bundle["best_name"]

st.title("Malnutrition Risk Calculator for Cancer Patients Undergoing Radiotherapy")
st.caption(f"Based on the {best_name} model (pre-radiotherapy variables) · For clinical decision support only; not a substitute for clinical judgment")

left, right = st.columns([1, 1.4])
with left:
    st.subheader("Enter pre-radiotherapy information")
    age    = st.number_input("Age (years)", 18, 100, 55)
    dose   = st.number_input("Total RT dose (Gy)", 30.0, 150.0, 66.0, step=0.5)
    fx     = st.number_input("Total RT fractions", 5, 60, 25)
    kps    = st.selectbox("KPS performance score", [100, 90, 80, 70, 60, 50], index=1)
    alb    = st.number_input("Pre-RT albumin (g/L)", 20.0, 60.0, 43.0, step=0.1)
    site   = st.selectbox("Tumor site", ["Head & neck / GI", "Other sites"])
    surg   = st.selectbox("Prior surgery", ["No", "Yes"])
    concur = st.selectbox("Concurrent chemotherapy or targeted therapy", ["No", "Yes"])
    go = st.button("Predict", type="primary")

def make_x():
    m = {'年龄': age, '放疗总剂量': dose, '放疗总次数': fx, 'KPS得分': kps, 'A_白蛋白（g/L）': alb,
         '肿瘤部位_头颈消化': 1 if site == "Head & neck / GI" else 0,
         '手术史': 1 if surg == "Yes" else 0,
         '同步静脉化疗或靶向': 1 if concur == "Yes" else 0}
    return pd.DataFrame([[m[f] for f in FEATURES]], columns=FEATURES, dtype=float)

def predict_with_ci(x):
    """Point estimate + approximate 95% interval. For RF, the interval is estimated
    from the distribution of per-tree predictions; other models give a point estimate only."""
    p = float(pipe.predict_proba(x)[0, 1])
    lo = hi = None
    clf = pipe.named_steps.get("clf", None)
    scaler = pipe.named_steps.get("scaler", None)
    if clf is not None and hasattr(clf, "estimators_") and hasattr(clf, "n_estimators"):
        xs = scaler.transform(x) if scaler is not None else x.values
        try:
            per_tree = np.array([t.predict_proba(xs)[0, 1] for t in clf.estimators_])
            lo, hi = np.percentile(per_tree, 2.5), np.percentile(per_tree, 97.5)
        except Exception:
            lo = hi = None
    return p, lo, hi

with right:
    st.subheader("Prediction result")
    if go:
        p, lo, hi = predict_with_ci(make_x())
        st.metric("Predicted probability of malnutrition", f"{p*100:.1f}%")
        level = "High risk" if p >= 0.5 else ("Intermediate risk" if p >= 0.25 else "Low risk")
        st.write(f"**Risk stratification: {level}**")
        # probability bar + confidence interval (Figure 3 style)
        fig, ax = plt.subplots(figsize=(7, 1.7))
        ax.barh([0], [p], color="#C0504D" if p >= 0.5 else ("#F0A500" if p >= 0.25 else "#4C9A2A"), height=0.4)
        if lo is not None:
            ax.errorbar(p, 0, xerr=[[p - lo], [hi - p]], fmt='o', color='black', capsize=5)
            st.caption(f"Approx. 95% interval: {lo*100:.1f}% – {hi*100:.1f}% (from random-forest per-tree distribution)")
        ax.set_xlim(0, 1); ax.set_yticks([]); ax.set_xlabel("Probability of malnutrition")
        for t in [0.25, 0.5]:
            ax.axvline(t, ls='--', color='gray', lw=1)
        st.pyplot(fig)
        st.info("Interpretation: probability ≥ 50% indicates high risk — consider early individualized "
                "nutritional assessment and intervention; 25%–50% intermediate risk — close monitoring; "
                "< 25% low risk.")
    else:
        st.write("Enter the information on the left and click **Predict**.")

st.divider()
st.caption("This is a single-center, pre-radiotherapy baseline prediction model; external validation is needed "
           "before generalizing to other radiotherapy techniques or institutions.")
