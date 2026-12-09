"""DoZeN stroke-risk explainer: Streamlit app.

Run locally:  streamlit run app.py
"""
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import sklearn
import streamlit as st

from stroke_model import MODEL_PATH, make_input_frame, train_bundle

st.set_page_config(page_title="Stroke risk explainer | DoZeN", layout="centered")

# Readable names for the 15 features the model sees
LABELS = {
    "age": "Age (years)",
    "bmi": "BMI",
    "age_c_sq": "Age squared (distance from average age)",
    "age_x_hypertension": "Age x hypertension",
    "age_x_heart_disease": "Age x heart disease",
    "age_x_glucose": "Age x glucose",
    "log_glucose": "Average glucose (mg/dL)",
    "hypertension": "Hypertension",
    "heart_disease": "Heart disease",
    "bmi_missing": "BMI not recorded",
    "work_type_children": "Work type: child / never worked",
    "Residence_type_Urban": "Urban residence",
    "smoking_status_Unknown": "Smoking status unknown",
    "glucose_band_diabetic": "Glucose 200 mg/dL or more",
    "glucose_band_normal": "Glucose below 140 mg/dL",
}

# Two real patients from the Week 3 test set (the SHAP waterfall cases) and one invented profile
EXAMPLES = {
    "Custom patient": dict(age=55.0, gender="Female", hypertension="No", heart_disease="No",
                           ever_married="Yes", work_type="Private", residence="Urban",
                           glucose=100.0, bmi=27.0, bmi_unknown=False, smoking="never smoked"),
    "Example A: 81-year-old woman, high glucose (stroke, caught by the model)": dict(
        age=81.0, gender="Female", hypertension="No", heart_disease="No", ever_married="Yes",
        work_type="Private", residence="Rural", glucose=184.40, bmi=27.5, bmi_unknown=False,
        smoking="never smoked"),
    "Example B: 32-year-old woman, smoker (stroke, missed by the model)": dict(
        age=32.0, gender="Female", hypertension="No", heart_disease="No", ever_married="Yes",
        work_type="Private", residence="Rural", glucose=76.13, bmi=29.9, bmi_unknown=False,
        smoking="smokes"),
    "Example C: 70-year-old man, hypertension and heart disease, BMI unknown": dict(
        age=70.0, gender="Male", hypertension="Yes", heart_disease="Yes", ever_married="Yes",
        work_type="Private", residence="Urban", glucose=210.0, bmi=28.0, bmi_unknown=True,
        smoking="Unknown"),
}


@st.cache_resource(show_spinner="Loading the model...")
def load_bundle():
    """Load the saved pipeline; if the file cannot be used, refit the same model from the CSV."""
    try:
        bundle = joblib.load(MODEL_PATH)
        if bundle.get("sklearn_version") != sklearn.__version__:
            raise RuntimeError("model.joblib was saved with a different scikit-learn version")
        return bundle
    except Exception:
        return train_bundle()


@st.cache_resource
def load_explainer():
    return shap.TreeExplainer(load_bundle()["pipeline"].named_steps["model"])


def explain(pipeline, row):
    """SHAP values for one patient, with feature values shown in original units."""
    X_model = pipeline[:-1].transform(row)             # the 15 scaled features the model sees
    X_units = pipeline[:3].transform(row)              # engineered features before scaling
    sv = load_explainer()(X_model)
    shown = []
    for col in X_model.columns:
        value = X_units[col].iloc[0] if col in X_units.columns else X_model[col].iloc[0]
        shown.append(float(np.exp(value)) if col == "log_glucose" else float(value) + 0.0)   # + 0.0 turns -0.0 into 0.0
    return shap.Explanation(values=np.asarray(sv.values)[0], base_values=float(np.ravel(sv.base_values)[0]),
                            data=np.array(shown), feature_names=[LABELS.get(c, c) for c in X_model.columns])


YES_NO = {"Hypertension", "Heart disease", "BMI not recorded", "Work type: child / never worked",
          "Urban residence", "Smoking status unknown", "Glucose 200 mg/dL or more", "Glucose below 140 mg/dL"}


def describe(name, value):
    """Readable 'factor: value' text for the plain-language summary."""
    if name in YES_NO:
        return f"{name}: {'yes' if value >= 0.5 else 'no'}"
    if name.startswith("Age squared"):
        return name
    if name.startswith("Age x"):
        return f"{name} (combined effect)"
    return f"{name} = {value:g}"


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


bundle = load_bundle()
pipeline, threshold, prevalence, metrics = (bundle["pipeline"], bundle["threshold"],
                                            bundle["prevalence"], bundle["metrics"])

# ----------------------------------------------------------------------------------------
# Landing section
# ----------------------------------------------------------------------------------------
st.title("Stroke risk explainer")
st.markdown(
    "Enter a patient profile and the model estimates the probability of stroke and shows "
    "**which factors raised or lowered that estimate**. Built by team DoZeN for the MSc Machine "
    "Learning group project, on the public Stroke Prediction Dataset (5,110 patients).")
st.warning("Educational demo only. This is not a medical device and not a diagnosis. "
           "A low score does not rule out stroke.")

tab_predict, tab_about = st.tabs(["Risk estimate", "About the model"])

# ----------------------------------------------------------------------------------------
# Tab 1: input form, prediction, SHAP explanation
# ----------------------------------------------------------------------------------------
with tab_predict:
    choice = st.selectbox("Start from", list(EXAMPLES))
    d = EXAMPLES[choice]
    k = str(list(EXAMPLES).index(choice))           # widget keys change with the example, so defaults reload

    with st.form("patient"):
        c1, c2 = st.columns(2)
        with c1:
            age = st.number_input("Age (years)", 0.0, 100.0, d["age"], 1.0, key="age" + k)
            glucose = st.number_input("Average glucose level (mg/dL)", 40.0, 400.0, d["glucose"], 1.0,
                                      key="glu" + k)
            bmi = st.number_input("BMI", 10.0, 100.0, d["bmi"], 0.1, key="bmi" + k)
            bmi_unknown = st.checkbox("BMI is unknown / not measured", d["bmi_unknown"], key="bmiu" + k)
            hypertension = st.radio("Hypertension", ["No", "Yes"], ["No", "Yes"].index(d["hypertension"]),
                                    horizontal=True, key="hyp" + k)
            heart_disease = st.radio("Heart disease", ["No", "Yes"], ["No", "Yes"].index(d["heart_disease"]),
                                     horizontal=True, key="hd" + k)
        with c2:
            smoking_levels = ["never smoked", "formerly smoked", "smokes", "Unknown"]
            smoking = st.selectbox("Smoking status", smoking_levels, smoking_levels.index(d["smoking"]),
                                   key="smk" + k)
            work_levels = ["Private", "Self-employed", "Govt_job", "children", "Never_worked"]
            work_type = st.selectbox("Work type", work_levels, work_levels.index(d["work_type"]), key="wt" + k)
            residence = st.radio("Residence", ["Urban", "Rural"], ["Urban", "Rural"].index(d["residence"]),
                                 horizontal=True, key="res" + k)
            gender = st.radio("Gender", ["Female", "Male"], ["Female", "Male"].index(d["gender"]),
                              horizontal=True, key="gen" + k)
            ever_married = st.radio("Ever married", ["Yes", "No"], ["Yes", "No"].index(d["ever_married"]),
                                    horizontal=True, key="mar" + k)
        submitted = st.form_submit_button("Estimate stroke risk", type="primary")

    if submitted:
        row = make_input_frame(age, gender, hypertension == "Yes", heart_disease == "Yes", ever_married,
                               work_type, residence, glucose, None if bmi_unknown else bmi, smoking)
        p = float(pipeline.predict_proba(row)[0, 1])
        explanation = explain(pipeline, row)

        st.subheader("Prediction")
        m1, m2 = st.columns(2)
        m1.metric("Estimated probability of stroke", f"{p:.1%}")
        m2.metric("Compared with the average patient in the data", f"{p / prevalence:.1f}x",
                  help=f"The stroke rate in the training data is {prevalence:.1%}.")
        if p >= threshold:
            st.error(f"**High risk: flagged.** The estimate is above the model's decision threshold of "
                     f"{threshold:.1%}. In the test data about 1 in 4 flagged patients had a stroke.")
        elif p >= prevalence:
            st.warning(f"**Elevated risk, not flagged.** Above the average stroke rate ({prevalence:.1%}) "
                       f"but below the decision threshold ({threshold:.1%}).")
        else:
            st.success(f"**Below-average risk.** Below the average stroke rate in the data ({prevalence:.1%}).")
        if age > 82 or glucose < 55 or glucose > 272:
            st.caption("Note: this profile is outside the range of the training data (age up to 82, "
                       "glucose 55 to 272 mg/dL), so the estimate is an extrapolation.")

        st.subheader("Why this estimate? (SHAP explanation)")
        contrib = pd.Series(explanation.values, index=explanation.feature_names)
        values = pd.Series(explanation.data, index=explanation.feature_names)
        up = contrib[contrib >= 0.02].sort_values(ascending=False).head(3)
        down = contrib[contrib <= -0.02].sort_values().head(3)
        lines = [f"- **{describe(n, values[n])}** raises the estimate ({c:+.2f})" for n, c in up.items()]
        lines += [f"- **{describe(n, values[n])}** lowers the estimate ({c:+.2f})" for n, c in down.items()]
        st.markdown("\n".join(lines) if lines else "No single factor moves this estimate noticeably.")
        if bmi_unknown:
            st.info("BMI is marked as unknown. In this dataset patients with a missing BMI had strokes "
                    "more often, so the model raises the estimate. This reflects how the data were "
                    "recorded, not a medical effect.")

        shap.plots.waterfall(explanation, max_display=10, show=False)
        fig = plt.gcf()
        st.pyplot(fig, clear_figure=True)
        plt.close(fig)
        base = explanation.base_values
        st.caption(
            f"How to read the plot: it starts at the bottom from the model's average output, "
            f"E[f(X)] = {base:.2f} on the log-odds scale (a probability of {sigmoid(base):.1%}). Each bar is "
            f"one factor: red bars push the risk up, blue bars push it down. The top value, "
            f"f(x) = {base + contrib.sum():.2f}, corresponds to this patient's probability of {p:.1%}. "
            f"Feature values are shown in original units. 'Age x ...' terms are age (centred at the "
            f"average age) multiplied by the condition.")

# ----------------------------------------------------------------------------------------
# Tab 2: about the model
# ----------------------------------------------------------------------------------------
with tab_about:
    st.subheader("What this is")
    st.markdown(
        "A tuned **Gradient Boosting** classifier inside a scikit-learn Pipeline. Raw inputs go "
        "straight into the saved Pipeline, which imputes BMI by age group, builds the engineered "
        "features, scales and one-hot encodes them, keeps the 15 most informative features "
        "(mutual information) and predicts. Explanations use SHAP `TreeExplainer`.")

    st.subheader("Research question")
    st.markdown(
        "Do explicit age-interaction features (age x hypertension, age x heart disease, "
        "age x glucose, age squared) improve stroke prediction under severe class imbalance, "
        "and only for a linear model? **Result: no.** They did not improve Logistic Regression and "
        "slightly hurt the tree ensembles, so the hypothesis was rejected.")

    st.subheader("How good is it?")
    st.table(pd.DataFrame({
        "Value": [f"{metrics['test_pr_auc']:.3f}", f"{metrics['test_roc_auc']:.3f}",
                  f"{metrics['test_strokes_caught']} of {metrics['test_strokes']}",
                  f"{metrics['test_false_alarms']}", f"{threshold:.3f}"]},
        index=["PR-AUC (test set; no-skill level is about 0.05)", "ROC-AUC (test set)",
               "Strokes caught at the decision threshold (test set)",
               "False alarms at the decision threshold (test set)",
               "Decision threshold (chosen on training folds)"]))
    st.markdown(
        f"Only {prevalence:.1%} of patients in the data had a stroke, so accuracy is misleading "
        f"and PR-AUC is the main metric. The model was trained on {metrics['n_train']:,} patients "
        f"and tested once on {metrics['n_test']:,}.")

    st.subheader("Which inputs matter")
    st.markdown(
        "Age dominates, followed by hypertension and heart disease (through their age "
        "interactions), glucose, and whether BMI was recorded. Feature selection removed gender, "
        "marital status, most work types and the known smoking categories, so changing those "
        "inputs does not change the estimate.")

    st.subheader("Limitations")
    st.markdown(
        "- It systematically misses strokes in **young patients without classic risk factors** "
        "(Example B). A low score must not be used to rule out stroke.\n"
        "- **Smoking is effectively not used**: only 'Unknown' survived feature selection.\n"
        "- A **missing BMI raises the estimate**, which is an artefact of data collection.\n"
        "- The percentages are **not calibrated** and come from one dataset with about 250 strokes; "
        "the test set has only 50, so all test metrics are uncertain.")
