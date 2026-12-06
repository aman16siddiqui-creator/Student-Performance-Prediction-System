"""Student Performance Prediction System - Streamlit app."""
import json
import warnings

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils import (INPUT_COLUMNS, MODEL_DIR, NUMERIC_RAW, CATEGORICAL, PASS_MARK, TARGET,
                   clean, grade_band, load_raw)

warnings.filterwarnings("ignore")
ACCENT = "#4F46E5"
PALETTE = ["#4F46E5", "#10B981", "#F59E0B", "#EF4444", "#06B6D4", "#8B5CF6"]

st.set_page_config(page_title="Student Performance Predictor", page_icon="🎓",
                   layout="wide", initial_sidebar_state="expanded")

st.markdown(f"""
<style>
.hero {{background: linear-gradient(120deg, {ACCENT}, #7C3AED); color: #fff; padding: 1.6rem 2rem;
        border-radius: 16px; margin-bottom: 1.2rem;}}
.hero h1 {{color:#fff; margin:0; font-size:2rem;}}
.hero p {{color:rgba(255,255,255,.88); margin:.3rem 0 0 0;}}
.card {{border:1px solid rgba(128,128,128,.28); border-radius:14px; padding:1rem 1.2rem;
        background: rgba(79,70,229,.07); height:100%;}}
.card .lbl {{font-size:.8rem; opacity:.75; text-transform:uppercase; letter-spacing:.05em;}}
.card .val {{font-size:2.2rem; font-weight:700; line-height:1.2;}}
.card .sub {{font-size:.85rem; opacity:.8;}}
.tip {{border-left:4px solid {ACCENT}; padding:.5rem .9rem; margin:.4rem 0;
       background: rgba(128,128,128,.08); border-radius:0 8px 8px 0;}}
div[data-testid="stForm"] {{border-radius:14px;}}
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# Loading (cached). If saved models are missing / incompatible, retrain once.
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner="Loading models…")
def load_artifacts():
    def _load():
        reg = joblib.load(MODEL_DIR / "regression_models.joblib")
        cls = joblib.load(MODEL_DIR / "classification_models.joblib")
        meta = json.loads((MODEL_DIR / "metadata.json").read_text())
        return reg, cls, meta
    try:
        return _load()
    except Exception:  # missing file or scikit-learn version mismatch -> retrain
        import train
        with st.spinner("Preparing models for this environment (first run only, a few minutes)…"):
            train.main()
        return _load()


@st.cache_data
def load_data():
    df = clean(load_raw())
    df["Pass"] = np.where(df[TARGET] >= PASS_MARK, "Pass", "Fail")
    return df


reg_bundle, cls_bundle, meta = load_artifacts()
df = load_data()
REG_MODELS, CLS_MODELS = reg_bundle["models"], cls_bundle["models"]
REG_BEST, CLS_BEST = reg_bundle["best"], cls_bundle["best"]

# --------------------------------------------------------------------------- #
# Human-readable labels
# --------------------------------------------------------------------------- #
EDU = {0: "None", 1: "Primary (4th grade)", 2: "5th–9th grade", 3: "Secondary", 4: "Higher education"}
TRAVEL = {1: "< 15 min", 2: "15–30 min", 3: "30–60 min", 4: "> 1 hour"}
STUDY = {1: "< 2 hours", 2: "2–5 hours", 3: "5–10 hours", 4: "> 10 hours"}
SCALE = {1: "1 – Very low", 2: "2 – Low", 3: "3 – Medium", 4: "4 – High", 5: "5 – Very high"}
FRIENDLY = {
    "G1": "First-period grade", "G2": "Second-period grade", "failures": "Past class failures",
    "absences": "Absences", "studytime": "Weekly study time", "higher": "Wants higher education",
    "Medu": "Mother's education", "Fedu": "Father's education", "goout": "Going out with friends",
    "Walc": "Weekend alcohol use", "Dalc": "Workday alcohol use", "age": "Age", "health": "Health status",
    "famrel": "Family relationship", "freetime": "Free time", "schoolsup": "Extra school support",
    "famsup": "Family support", "paid": "Paid extra classes", "romantic": "In a relationship",
    "internet": "Internet at home", "traveltime": "Travel time to school", "school": "School",
    "sex": "Sex", "address": "Home address type", "famsize": "Family size", "Pstatus": "Parents' status",
    "Mjob": "Mother's job", "Fjob": "Father's job", "reason": "Reason for school", "guardian": "Guardian",
    "activities": "Extra-curricular activities", "nursery": "Attended nursery",
}
ORDINAL = ("Medu", "Fedu", "studytime", "traveltime")
yn = lambda v: "Yes" if v == "yes" else "No"


def fmt_value(col, v):
    if col in ("Medu", "Fedu"):
        return EDU[int(v)]
    if col == "studytime":
        return STUDY[int(v)]
    if col == "traveltime":
        return TRAVEL[int(v)]
    if isinstance(v, str):
        return yn(v) if v in ("yes", "no") else v
    return f"{v:g}"


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.markdown("## 🎓 Student Predictor")
    page = st.radio("Navigate", ["🎯 Predict", "📊 Data Explorer", "🏆 Model Performance", "ℹ️ About"],
                    label_visibility="collapsed")
    st.divider()
    if page == "🎯 Predict":
        st.markdown("**Model selection**")
        reg_name = st.selectbox("Grade model (regression)", list(REG_MODELS),
                                index=list(REG_MODELS).index(REG_BEST),
                                format_func=lambda m: f"{m} ⭐" if m == REG_BEST else m)
        cls_name = st.selectbox("Pass/Fail model (classification)", list(CLS_MODELS),
                                index=list(CLS_MODELS).index(CLS_BEST),
                                format_func=lambda m: f"{m} ⭐" if m == CLS_BEST else m)
        st.caption("⭐ = best model selected during training")
        st.divider()
    st.caption("Dataset: UCI Student Performance (Math) · 395 students")
    st.caption("Devixo Solutions · AI/ML Internship · Task 04")


def hero(title, subtitle):
    st.markdown(f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)


def card(label, value, sub=""):
    return f'<div class="card"><div class="lbl">{label}</div><div class="val">{value}</div><div class="sub">{sub}</div></div>'


# =========================================================================== #
# PAGE 1 — PREDICT
# =========================================================================== #
if page == "🎯 Predict":
    hero("🎓 Student Performance Prediction",
         "Enter a student's details to predict their final grade (0–20) and the chance of passing.")

    with st.form("student_form"):
        t1, t2, t3 = st.tabs(["📚 Academic", "👨‍👩‍👧 Background", "🎮 Lifestyle"])
        with t1:
            c1, c2, c3 = st.columns(3)
            G1 = c1.slider("First-period grade (G1)", 0, 20, 11, help="Grade out of 20")
            G2 = c2.slider("Second-period grade (G2)", 0, 20, 11, help="Grade out of 20")
            absences = c3.slider("Number of absences", 0, 75, 4)
            c1, c2, c3 = st.columns(3)
            failures = c1.selectbox("Past class failures", [0, 1, 2, 3], help="3 means 3 or more")
            studytime = c2.selectbox("Weekly study time", list(STUDY), index=1, format_func=STUDY.get)
            higher = c3.selectbox("Wants higher education?", ["yes", "no"], format_func=yn)
            c1, c2, c3 = st.columns(3)
            schoolsup = c1.selectbox("Extra school support?", ["no", "yes"], format_func=yn)
            paid = c2.selectbox("Paid extra classes (maths)?", ["no", "yes"], format_func=yn)
            school = c3.selectbox("School", ["GP", "MS"], format_func=lambda s: {"GP": "Gabriel Pereira", "MS": "Mousinho da Silveira"}[s])
        with t2:
            c1, c2, c3 = st.columns(3)
            sex = c1.selectbox("Sex", ["F", "M"], format_func=lambda s: {"F": "Female", "M": "Male"}[s])
            age = c2.slider("Age", 15, 22, 17)
            address = c3.selectbox("Home address", ["U", "R"], format_func=lambda s: {"U": "Urban", "R": "Rural"}[s])
            c1, c2, c3 = st.columns(3)
            Medu = c1.selectbox("Mother's education", list(EDU), index=3, format_func=EDU.get)
            Fedu = c2.selectbox("Father's education", list(EDU), index=2, format_func=EDU.get)
            guardian = c3.selectbox("Guardian", ["mother", "father", "other"], format_func=str.capitalize)
            c1, c2, c3 = st.columns(3)
            Mjob = c1.selectbox("Mother's job", ["at_home", "health", "services", "teacher", "other"],
                                index=4, format_func=lambda s: s.replace("_", " ").capitalize())
            Fjob = c2.selectbox("Father's job", ["at_home", "health", "services", "teacher", "other"],
                                index=4, format_func=lambda s: s.replace("_", " ").capitalize())
            famsize = c3.selectbox("Family size", ["GT3", "LE3"], format_func=lambda s: {"GT3": "More than 3", "LE3": "3 or fewer"}[s])
            c1, c2, c3 = st.columns(3)
            Pstatus = c1.selectbox("Parents live", ["T", "A"], format_func=lambda s: {"T": "Together", "A": "Apart"}[s])
            famsup = c2.selectbox("Family educational support?", ["yes", "no"], format_func=yn)
            famrel = c3.select_slider("Family relationship quality", [1, 2, 3, 4, 5], value=4, format_func=SCALE.get)
        with t3:
            c1, c2, c3 = st.columns(3)
            freetime = c1.select_slider("Free time after school", [1, 2, 3, 4, 5], value=3, format_func=SCALE.get)
            goout = c2.select_slider("Going out with friends", [1, 2, 3, 4, 5], value=3, format_func=SCALE.get)
            health = c3.select_slider("Current health status", [1, 2, 3, 4, 5], value=4, format_func=SCALE.get)
            c1, c2, c3 = st.columns(3)
            Dalc = c1.select_slider("Workday alcohol use", [1, 2, 3, 4, 5], value=1, format_func=SCALE.get)
            Walc = c2.select_slider("Weekend alcohol use", [1, 2, 3, 4, 5], value=1, format_func=SCALE.get)
            traveltime = c3.selectbox("Home-to-school travel", list(TRAVEL), format_func=TRAVEL.get)
            c1, c2, c3 = st.columns(3)
            activities = c1.selectbox("Extra-curricular activities?", ["no", "yes"], format_func=yn)
            romantic = c2.selectbox("In a romantic relationship?", ["no", "yes"], format_func=yn)
            internet = c3.selectbox("Internet at home?", ["yes", "no"], format_func=yn)
            c1, c2, c3 = st.columns(3)
            nursery = c1.selectbox("Attended nursery school?", ["yes", "no"], format_func=yn)
            reason = c2.selectbox("Reason for choosing school", ["course", "home", "reputation", "other"],
                                  format_func=str.capitalize)
        submitted = st.form_submit_button("🔮 Predict Performance", type="primary", width="stretch")

    if submitted:
        g = globals()
        st.session_state["inputs"] = {c: g[c] for c in INPUT_COLUMNS}

    if "inputs" not in st.session_state:
        st.info("Fill in the form above and press **Predict Performance** to see the result.")
    else:
        inp = st.session_state["inputs"]
        X = pd.DataFrame([inp])[INPUT_COLUMNS]
        reg, cls = REG_MODELS[reg_name], CLS_MODELS[cls_name]
        grade = float(np.clip(reg.predict(X)[0], 0, 20))
        prob = float(cls.predict_proba(X)[0, 1])
        letter, desc = grade_band(grade)
        rmse = next(r["RMSE"] for r in meta["regression"]["results"]
                    if r["Model"] == reg_name and r["Stage"] == "Tuned")
        risk, risk_icon = (("Low", "🟢") if prob >= 0.8 else ("Moderate", "🟡") if prob >= 0.5 else ("High", "🔴"))

        st.markdown("### 📋 Prediction Result")
        c1, c2, c3, c4 = st.columns(4)
        c1.markdown(card("Predicted final grade", f"{grade:.1f}<span style='font-size:1rem'> / 20</span>",
                         f"Typical error ± {rmse:.1f} points"), unsafe_allow_html=True)
        c2.markdown(card("Pass probability", f"{prob * 100:.0f}%", f"Pass = final grade ≥ {PASS_MARK}"),
                    unsafe_allow_html=True)
        c3.markdown(card("Performance band", f"{letter}", desc), unsafe_allow_html=True)
        c4.markdown(card("Risk of failing", f"{risk_icon} {risk}", f"Using {cls_name}"), unsafe_allow_html=True)
        st.write("")

        if prob >= 0.5:
            st.success(f"✅ This student is **likely to pass** (predicted grade {grade:.1f}/20, {desc.lower()}).")
        else:
            st.error(f"⚠️ This student is **at risk of failing** (predicted grade {grade:.1f}/20). "
                     "Early support is recommended.")

        g1, g2 = st.columns(2)
        with g1:
            fig = go.Figure(go.Indicator(
                mode="gauge+number", value=prob * 100, number={"suffix": "%"},
                title={"text": "Probability of passing"},
                gauge={"axis": {"range": [0, 100]}, "bar": {"color": ACCENT},
                       "steps": [{"range": [0, 50], "color": "rgba(239,68,68,.30)"},
                                 {"range": [50, 80], "color": "rgba(245,158,11,.30)"},
                                 {"range": [80, 100], "color": "rgba(16,185,129,.30)"}]}))
            fig.update_layout(height=320, margin=dict(t=60, b=10, l=30, r=30))
            st.plotly_chart(fig, width="stretch")
        with g2:
            avg = [df["G1"].mean(), df["G2"].mean(), df[TARGET].mean()]
            fig = go.Figure()
            fig.add_scatter(x=["G1", "G2", "Final (predicted)"], y=[inp["G1"], inp["G2"], grade],
                            mode="lines+markers", name="This student", line=dict(color=ACCENT, width=4),
                            marker=dict(size=11))
            fig.add_scatter(x=["G1", "G2", "Final (predicted)"], y=avg, mode="lines+markers",
                            name="Class average", line=dict(color="#F59E0B", dash="dash"))
            fig.update_layout(title="Grade trajectory vs class average", height=320, yaxis=dict(range=[0, 20], title="Grade"),
                              margin=dict(t=60, b=10), legend=dict(orientation="h", y=-0.15))
            st.plotly_chart(fig, width="stretch")

        # ---- feature importance: what drives this model + this student's values
        st.markdown("### 🔍 What drives the prediction")
        imp = pd.Series(meta["regression"]["importance"][reg_name]).sort_values(ascending=False).head(6)
        a, b = st.columns([3, 2])
        with a:
            fig = px.bar(imp[::-1], orientation="h", color_discrete_sequence=[ACCENT],
                         labels={"value": "Importance (drop in R² when shuffled)", "index": ""})
            fig.update_yaxes(ticktext=[FRIENDLY.get(i, i) for i in imp[::-1].index], tickvals=list(imp[::-1].index))
            fig.update_layout(showlegend=False, height=330, margin=dict(t=10, b=10))
            st.plotly_chart(fig, width="stretch")
        with b:
            rows = []
            for f in imp.index:
                ref = fmt_value(f, df[f].mode()[0]) if (f in CATEGORICAL or f in ORDINAL) else f"{df[f].mean():.1f}"
                rows.append({"Factor": FRIENDLY.get(f, f), "This student": fmt_value(f, inp[f]),
                             "Class avg / typical": ref})
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
            st.caption(f"Top factors for **{reg_name}** (permutation importance on the test set).")

        # ---- personalised suggestions
        st.markdown("### 💡 Suggestions")
        tips = []
        if inp["G2"] < inp["G1"]:
            tips.append("📉 Grades are **declining** from period 1 to 2 — a quick review with the teacher could stop the slide.")
        if inp["failures"] > 0:
            tips.append("📚 Past failures are one of the strongest warning signs — consider remedial sessions on weak topics.")
        if inp["absences"] > df["absences"].mean() + 2:
            tips.append(f"🏫 **{inp['absences']} absences** is above the class average ({df['absences'].mean():.0f}) — improving attendance helps.")
        if inp["studytime"] <= 1:
            tips.append("⏱️ Study time is under 2 hours/week — even a small increase tends to correlate with better results.")
        if inp["Walc"] >= 4 or inp["Dalc"] >= 3:
            tips.append("🥤 High alcohol use is associated with lower grades — worth a supportive conversation.")
        if inp["goout"] >= 4 and inp["studytime"] <= 2:
            tips.append("🎉 Lots of going out with limited study time — a better balance may raise performance.")
        if inp["higher"] == "no":
            tips.append("🎯 Motivation matters: students who want higher education score noticeably higher on average.")
        if inp["schoolsup"] == "no" and inp["G2"] < PASS_MARK:
            tips.append("🤝 Below the pass mark without extra school support — enrolling in support classes is advisable.")
        if not tips:
            tips.append("🌟 No major risk factors detected — keep up the good work!")
        for t in tips[:5]:
            st.markdown(f'<div class="tip">{t}</div>', unsafe_allow_html=True)

        out = pd.DataFrame([{**inp, "predicted_G3": round(grade, 2), "pass_probability": round(prob, 4),
                             "grade_model": reg_name, "pass_model": cls_name}])
        st.download_button("⬇️ Download this prediction (CSV)", out.to_csv(index=False).encode(),
                           "student_prediction.csv", "text/csv")


# =========================================================================== #
# PAGE 2 — DATA EXPLORER
# =========================================================================== #
elif page == "📊 Data Explorer":
    hero("📊 Data Explorer", "Explore the dataset behind the model: distributions, relationships and data quality.")
    pp = meta["preprocessing"]
    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(card("Students", pp["rows_clean"], f"{pp['columns']} columns"), unsafe_allow_html=True)
    c2.markdown(card("Average final grade", f"{df[TARGET].mean():.1f}", "out of 20"), unsafe_allow_html=True)
    c3.markdown(card("Pass rate", f"{pp['pass_rate'] * 100:.0f}%", f"G3 ≥ {PASS_MARK}"), unsafe_allow_html=True)
    c4.markdown(card("Missing / duplicates", f"{pp['missing_values']} / {pp['duplicates_removed']}", "found in raw data"),
                unsafe_allow_html=True)
    st.write("")

    tab1, tab2, tab3, tab4, tab5 = st.tabs(["📈 Distributions", "🔗 Relationships", "🌡️ Correlations",
                                            "🧹 Data quality", "🗂️ Raw data"])
    with tab1:
        a, b = st.columns(2)
        with a:
            fig = px.histogram(df, x=TARGET, nbins=21, color="Pass", color_discrete_map={"Pass": "#10B981", "Fail": "#EF4444"},
                               title="Final grade (G3) distribution", labels={TARGET: "Final grade"})
            st.plotly_chart(fig, width="stretch")
        with b:
            fig = px.pie(df, names="Pass", hole=.5, title="Pass vs Fail", color="Pass",
                         color_discrete_map={"Pass": "#10B981", "Fail": "#EF4444"})
            st.plotly_chart(fig, width="stretch")
        feat = st.selectbox("Distribution of…", ["age", "absences", "studytime", "failures", "goout", "Walc", "health", "G1", "G2"],
                            format_func=lambda c: FRIENDLY.get(c, c))
        fig = px.histogram(df, x=feat, color_discrete_sequence=[ACCENT], nbins=25, title=f"{FRIENDLY.get(feat, feat)} distribution")
        st.plotly_chart(fig, width="stretch")
    with tab2:
        a, b = st.columns(2)
        with a:
            xcol = st.selectbox("Compare final grade by…", [c for c in INPUT_COLUMNS if c not in ("G1", "G2", "absences", "age")],
                                index=[c for c in INPUT_COLUMNS if c not in ("G1", "G2", "absences", "age")].index("studytime"),
                                format_func=lambda c: FRIENDLY.get(c, c))
            fig = px.box(df.sort_values(xcol), x=xcol, y=TARGET, color_discrete_sequence=[ACCENT], points="outliers",
                         title=f"Final grade by {FRIENDLY.get(xcol, xcol).lower()}")
            fig.update_xaxes(type="category")
            st.plotly_chart(fig, width="stretch")
        with b:
            prev = st.selectbox("Final grade vs…", ["G2", "G1", "absences", "age"], format_func=lambda c: FRIENDLY.get(c, c))
            fig = px.scatter(df, x=prev, y=TARGET, color="Pass", opacity=.7,
                             color_discrete_map={"Pass": "#10B981", "Fail": "#EF4444"},
                             title=f"Final grade vs {FRIENDLY.get(prev, prev).lower()}")
            m, c0 = np.polyfit(df[prev], df[TARGET], 1)
            xs = np.array([df[prev].min(), df[prev].max()])
            fig.add_scatter(x=xs, y=m * xs + c0, mode="lines", name="Trend", line=dict(color="#F59E0B", width=3))
            st.plotly_chart(fig, width="stretch")
        avgs = df.groupby("failures")[TARGET].mean().reset_index()
        a, b = st.columns(2)
        a.plotly_chart(px.bar(avgs, x="failures", y=TARGET, color_discrete_sequence=[ACCENT],
                              title="Average final grade by past failures", labels={TARGET: "Avg G3"}), width="stretch")
        hl = df.groupby("higher")[TARGET].mean().reset_index()
        b.plotly_chart(px.bar(hl, x="higher", y=TARGET, color_discrete_sequence=["#10B981"],
                              title="Average final grade by wanting higher education", labels={TARGET: "Avg G3"}),
                       width="stretch")
    with tab3:
        num = df[NUMERIC_RAW + [TARGET]]
        corr = num.corr().round(2)
        fig = px.imshow(corr, text_auto=".1f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1, aspect="auto",
                        title="Correlation heatmap (numeric features)")
        fig.update_layout(height=650)
        st.plotly_chart(fig, width="stretch")
        top = corr[TARGET].drop(TARGET).sort_values()
        st.plotly_chart(px.bar(top, orientation="h", color=top, color_continuous_scale="RdBu_r",
                               title="Correlation with final grade", labels={"value": "Correlation", "index": ""})
                        .update_layout(coloraxis_showscale=False, height=520), width="stretch")
    with tab4:
        st.markdown("**Cleaning steps applied during training**")
        st.markdown(f"""
- **Missing values:** {pp['missing_values']} found (median / most-frequent imputers are still part of the pipeline for safety)
- **Duplicates:** {pp['duplicates_removed']} removed
- **Outliers:** detected with the IQR rule; heavy-tailed `absences` is **capped** at the upper fence
- **Encoding:** {len(pp['categorical_features'])} categorical features one-hot encoded
- **Scaling:** {len(pp['numeric_features']) + len(pp['engineered_features'])} numeric features standardised
- **Feature engineering:** {', '.join(f'`{f}`' for f in pp['engineered_features'])}
""")
        out = pd.DataFrame(pp["outliers"]).T.rename(columns={"lower": "Lower fence", "upper": "Upper fence", "count": "Outliers"})
        out = out.sort_values("Outliers", ascending=False)
        out.index = [FRIENDLY.get(i, i) for i in out.index]
        st.dataframe(out, width="stretch")
    with tab5:
        st.dataframe(df.drop(columns="Pass"), width="stretch", height=450)
        st.download_button("⬇️ Download dataset (CSV)", df.drop(columns="Pass").to_csv(index=False).encode(),
                           "student_data.csv", "text/csv")


# =========================================================================== #
# PAGE 3 — MODEL PERFORMANCE
# =========================================================================== #
elif page == "🏆 Model Performance":
    hero("🏆 Model Performance", "Six models per task were trained, tuned (GridSearchCV & RandomizedSearchCV) and compared.")
    tabR, tabC = st.tabs(["📈 Regression — final grade", "✅ Classification — pass / fail"])

    with tabR:
        R = pd.DataFrame(meta["regression"]["results"])
        st.success(f"Best model (highest tuned cross-validated R²): **{REG_BEST}**")
        tuned = R[R.Stage == "Tuned"].set_index("Model")
        base = R[R.Stage == "Baseline"].set_index("Model")
        best = tuned.loc[REG_BEST]
        c1, c2, c3, c4 = st.columns(4)
        c1.markdown(card("R² (test)", f"{best['R2']:.3f}"), unsafe_allow_html=True)
        c2.markdown(card("MAE", f"{best['MAE']:.2f}", "grade points"), unsafe_allow_html=True)
        c3.markdown(card("RMSE", f"{best['RMSE']:.2f}", "grade points"), unsafe_allow_html=True)
        c4.markdown(card("MSE", f"{best['MSE']:.2f}"), unsafe_allow_html=True)
        st.write("")
        st.markdown("#### Before vs after tuning (test set)")
        show = base[["MAE", "MSE", "RMSE", "R2", "CV_Score"]].join(
            tuned[["MAE", "MSE", "RMSE", "R2", "CV_Score", "Method"]], lsuffix=" (before)", rsuffix=" (after)")
        st.dataframe(show.round(3), width="stretch")
        metric = st.selectbox("Chart metric", ["R2", "RMSE", "MAE", "CV_Score"], key="rm")
        st.plotly_chart(px.bar(R, x="Model", y=metric, color="Stage", barmode="group",
                               color_discrete_sequence=["#94A3B8", ACCENT], title=f"{metric}: baseline vs tuned"),
                        width="stretch")
        a, b = st.columns(2)
        act = np.array(meta["regression"]["test_actual"])
        prd = np.array(meta["regression"]["test_pred"])
        with a:
            fig = px.scatter(x=act, y=prd, labels={"x": "Actual grade", "y": "Predicted grade"},
                             title=f"Predicted vs actual — {REG_BEST}", color_discrete_sequence=[ACCENT])
            fig.add_scatter(x=[0, 20], y=[0, 20], mode="lines", line=dict(color="#EF4444", dash="dash"), name="Perfect")
            st.plotly_chart(fig, width="stretch")
        with b:
            st.plotly_chart(px.histogram(x=prd - act, nbins=20, color_discrete_sequence=["#10B981"],
                                         labels={"x": "Residual (predicted − actual)"}, title="Residuals"),
                            width="stretch")
        sel = st.selectbox("Feature importance for…", list(REG_MODELS), index=list(REG_MODELS).index(REG_BEST), key="ri")
        imp = pd.Series(meta["regression"]["importance"][sel]).sort_values(ascending=False).head(12)[::-1]
        fig = px.bar(imp, orientation="h", color_discrete_sequence=[ACCENT], title=f"Top 12 features — {sel}",
                     labels={"value": "Importance (drop in R²)", "index": ""})
        fig.update_yaxes(ticktext=[FRIENDLY.get(i, i) for i in imp.index], tickvals=list(imp.index))
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, width="stretch")
        with st.expander("Best hyper-parameters found"):
            st.json({k: v["params"] | {"search": v["method"]} for k, v in meta["regression"]["best_params"].items()})

    with tabC:
        C = pd.DataFrame(meta["classification"]["results"])
        st.success(f"Best model (highest tuned cross-validated F1): **{CLS_BEST}**")
        tuned = C[C.Stage == "Tuned"].set_index("Model")
        base = C[C.Stage == "Baseline"].set_index("Model")
        best = tuned.loc[CLS_BEST]
        c1, c2, c3, c4, c5 = st.columns(5)
        for col, m in zip((c1, c2, c3, c4, c5), ["Accuracy", "Precision", "Recall", "F1", "ROC_AUC"]):
            col.markdown(card(m.replace("_", "-"), f"{best[m]:.3f}"), unsafe_allow_html=True)
        st.write("")
        st.markdown("#### Before vs after tuning (test set)")
        cols = ["Accuracy", "Precision", "Recall", "F1", "ROC_AUC", "CV_Score"]
        show = base[cols].join(tuned[cols + ["Method"]], lsuffix=" (before)", rsuffix=" (after)")
        st.dataframe(show.round(3), width="stretch")
        metric = st.selectbox("Chart metric", ["F1", "Accuracy", "Precision", "Recall", "ROC_AUC", "CV_Score"], key="cm")
        st.plotly_chart(px.bar(C, x="Model", y=metric, color="Stage", barmode="group",
                               color_discrete_sequence=["#94A3B8", ACCENT], title=f"{metric}: baseline vs tuned"),
                        width="stretch")
        a, b = st.columns(2)
        with a:
            sel = st.selectbox("Confusion matrix for…", list(CLS_MODELS), index=list(CLS_MODELS).index(CLS_BEST), key="cmx")
            cm = np.array(meta["classification"]["confusion_matrices"][sel])
            fig = px.imshow(cm, text_auto=True, x=["Pred Fail", "Pred Pass"], y=["Actual Fail", "Actual Pass"],
                            color_continuous_scale="Purples", title=f"Confusion matrix — {sel}")
            fig.update_layout(coloraxis_showscale=False)
            st.plotly_chart(fig, width="stretch")
        with b:
            fig = go.Figure()
            for i, (n, r) in enumerate(meta["classification"]["roc"].items()):
                auc = tuned.loc[n, "ROC_AUC"]
                fig.add_scatter(x=r["fpr"], y=r["tpr"], mode="lines", name=f"{n} ({auc:.2f})",
                                line=dict(color=PALETTE[i % len(PALETTE)], width=4 if n == CLS_BEST else 2))
            fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color="grey", dash="dash"), showlegend=False)
            fig.update_layout(title="ROC curves (tuned models)", xaxis_title="False positive rate",
                              yaxis_title="True positive rate", legend=dict(orientation="h", y=-0.25))
            st.plotly_chart(fig, width="stretch")
        sel = st.selectbox("Feature importance for…", list(CLS_MODELS), index=list(CLS_MODELS).index(CLS_BEST), key="ci")
        imp = pd.Series(meta["classification"]["importance"][sel]).sort_values(ascending=False).head(12)[::-1]
        fig = px.bar(imp, orientation="h", color_discrete_sequence=["#10B981"], title=f"Top 12 features — {sel}",
                     labels={"value": "Importance (drop in F1)", "index": ""})
        fig.update_yaxes(ticktext=[FRIENDLY.get(i, i) for i in imp.index], tickvals=list(imp.index))
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, width="stretch")
        with st.expander("Best hyper-parameters found"):
            st.json({k: v["params"] | {"search": v["method"]} for k, v in meta["classification"]["best_params"].items()})


# =========================================================================== #
# PAGE 4 — ABOUT
# =========================================================================== #
else:
    hero("ℹ️ About this project", "End-to-end machine-learning application — from raw data to a deployed web app.")
    pp = meta["preprocessing"]
    st.markdown(f"""
### Goal
Predict a student's **final grade (G3, 0–20)** and whether they will **pass (G3 ≥ {PASS_MARK})** from academic,
family and lifestyle information, so teachers can spot at-risk students early.

### Dataset
UCI *Student Performance* (Mathematics course) — **{pp['rows_clean']} students, {pp['columns']} attributes**,
from two Portuguese secondary schools (Cortez & Silva, 2008).

### Pipeline
1. **Data processing** — missing values, duplicates, IQR outlier detection + capping, one-hot encoding,
   standard scaling, 6 engineered features (`{'`, `'.join(pp['engineered_features'])}`)
2. **Model development** — 6 regression + 6 classification models compared on a hold-out test set and 5-fold CV
3. **Hyper-parameter tuning** — `GridSearchCV` and `RandomizedSearchCV`; before/after comparison
4. **Model saving** — full scikit-learn `Pipeline` stored with Joblib (accepts raw input)
5. **Streamlit app** — prediction form, probability, feature importance, data visualisation, model performance, model selection

### Good to know
- G1 and G2 (earlier-period grades) are the strongest predictors; the model is most reliable when they are provided.
- With only {pp['rows_clean']} students, test-set differences between models of ~1–2% are within noise.
- This is a decision-support tool, not a verdict on any student.
""")
