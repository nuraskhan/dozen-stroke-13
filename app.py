"""DoZeN stroke-risk explainer: Streamlit app.

Run locally:  streamlit run app.py

Structure: stroke_model.py holds the Pipeline and training code, ui.py holds the
design (CSS + HTML blocks), and this file wires the widgets to the model.
"""
import joblib
import matplotlib.pyplot as plt
import numpy as np
import shap
import sklearn
import streamlit as st

import ui
from stroke_model import MODEL_PATH, make_input_frame, train_bundle

st.set_page_config(page_title="Stroke Risk Explainer | DoZeN", layout="wide")

# ----------------------------------------------------------------------------------------
# Form state: defaults, example patients, callbacks
# ----------------------------------------------------------------------------------------
DEFAULTS = dict(age=55.0, glucose=100.0, bmi=27.0, bmi_unknown=False, hypertension="No", heart="No",
                smoking="never", work="Private", residence="Urban", gender="Female", married="Yes")

# A and B are the two SHAP waterfall patients from the Week 3 test set; C is an invented profile.
EXAMPLES = {
    "a": dict(DEFAULTS, age=81.0, glucose=184.40, bmi=27.5, residence="Rural"),
    "b": dict(DEFAULTS, age=32.0, glucose=76.13, bmi=29.9, smoking="smokes", residence="Rural"),
    "c": dict(DEFAULTS, age=70.0, glucose=210.0, bmi_unknown=True, hypertension="Yes", heart="Yes",
              smoking="unknown", gender="Male"),
}
CHIPS = {
    "a": "**81-year-old, high glucose**  \nHad a stroke · caught by the model",
    "b": "**32-year-old smoker**  \nHad a stroke · missed by the model",
    "c": "**70-year-old, hypertension + heart disease**  \nBMI unknown",
}
SLIDERS = {"age": (0.0, 100.0, 1.0), "glucose": (40.0, 400.0, 1.0), "bmi": (10.0, 100.0, 0.5)}   # min, max, step
SMOKING = {"never": "never smoked", "formerly": "formerly smoked", "smokes": "smokes", "unknown": "Unknown"}
WORK = {"Private": "Private", "Self-employed": "Self-employed", "Govt_job": "Government job",
        "children": "Children", "Never_worked": "Never worked"}


def to_slider(name, value):
    """Nearest slider position for a typed number."""
    lo, hi, step = SLIDERS[name]
    return float(min(hi, max(lo, round(value / step) * step)))


def set_form(values):
    for key, value in values.items():
        st.session_state[key] = value
    for name in SLIDERS:
        st.session_state[name + "_sl"] = to_slider(name, values[name])


def current_form():
    return {key: st.session_state[key] for key in DEFAULTS}


def number_changed(name):            # typed number -> move the slider
    st.session_state[name + "_sl"] = to_slider(name, st.session_state[name])


def slider_moved(name):              # slider -> update the number
    st.session_state[name] = float(st.session_state[name + "_sl"])


def estimate():
    st.session_state["result"] = current_form()


def load_example(key):
    set_form(EXAMPLES[key])
    estimate()


if "age" not in st.session_state:
    set_form(DEFAULTS)
    st.session_state["result"] = None


# ----------------------------------------------------------------------------------------
# Model and explanation
# ----------------------------------------------------------------------------------------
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


def predict_and_explain(pipeline, form):
    """Probability, SHAP base value and one readable entry per model feature."""
    bmi = None if form["bmi_unknown"] else form["bmi"]
    hyp, heart = form["hypertension"] == "Yes", form["heart"] == "Yes"
    row = make_input_frame(form["age"], form["gender"], hyp, heart, form["married"], form["work"],
                           form["residence"], form["glucose"], bmi, SMOKING[form["smoking"]])
    p = float(pipeline.predict_proba(row)[0, 1])

    X_model = pipeline[:-1].transform(row)                       # the 15 scaled features the model sees
    sv = load_explainer()(X_model)
    contrib = dict(zip(X_model.columns, np.asarray(sv.values)[0]))
    base = float(np.ravel(sv.base_values)[0])
    bmi_used = float(pipeline[:1].transform(row)["bmi"].iloc[0])  # typed BMI, or the age-group median

    def yes_no(flag):
        return "Yes" if flag else "No"

    age, glu = form["age"], form["glucose"]
    # feature -> (card title, card value, waterfall label, value for the standard SHAP plot)
    described = {
        "age": ("Age", f"{age:g} years", f"Age = {age:g}", age),
        "bmi": ("BMI", f"{bmi_used:g}" if bmi is not None else f"unknown, filled with {bmi_used:g}",
                f"BMI = {bmi_used:g}" + ("" if bmi is not None else " (filled in)"), bmi_used),
        "age_c_sq": ("Age squared", "non-linear age effect", "Age squared", age),
        "age_x_hypertension": ("Age × hypertension", f"Hypertension: {yes_no(hyp)}",
                               f"Age × hypertension ({yes_no(hyp).lower()})", float(hyp)),
        "age_x_heart_disease": ("Age × heart disease", f"Heart disease: {yes_no(heart)}",
                                f"Age × heart disease ({yes_no(heart).lower()})", float(heart)),
        "age_x_glucose": ("Age × glucose", f"{age:g} y × {glu:g} mg/dL", "Age × glucose", glu),
        "log_glucose": ("Average glucose", f"{glu:g} mg/dL", f"Average glucose = {glu:g} mg/dL", glu),
        "hypertension": ("Hypertension", yes_no(hyp), f"Hypertension = {yes_no(hyp)}", float(hyp)),
        "heart_disease": ("Heart disease", yes_no(heart), f"Heart disease = {yes_no(heart)}", float(heart)),
        "bmi_missing": ("BMI recorded", yes_no(bmi is not None), f"BMI recorded = {yes_no(bmi is not None)}",
                        float(bmi is None)),
    }
    factors = []
    for col, value in contrib.items():
        if col in described:
            name, val, label, shown = described[col]
        else:                                                   # one-hot flags kept by feature selection
            on = bool(X_model[col].iloc[0] >= 0.5)
            name = {"work_type_children": "Child / never worked", "Residence_type_Urban": "Urban residence",
                    "smoking_status_Unknown": "Smoking status unknown",
                    "glucose_band_diabetic": "Glucose 200 mg/dL or more",
                    "glucose_band_normal": "Glucose below 140 mg/dL"}.get(col, col)
            val, label, shown = yes_no(on), f"{name} = {yes_no(on)}", float(on)
        factors.append({"name": name, "val": val, "label": label, "shap": float(value), "shown": shown})
    factors.sort(key=lambda f: abs(f["shap"]), reverse=True)
    return p, base, factors


bundle = load_bundle()
pipeline, threshold, prevalence, metrics = (bundle["pipeline"], bundle["threshold"],
                                            bundle["prevalence"], bundle["metrics"])

theme = "dark" if getattr(st.context.theme, "type", "light") == "dark" else "light"
st.html(ui.css(theme))

# ----------------------------------------------------------------------------------------
# Hero and example patients
# ----------------------------------------------------------------------------------------
st.html(ui.hero())
form_now = current_form()
for col, key in zip(st.columns(3), EXAMPLES):
    active = form_now == EXAMPLES[key]
    col.button(CHIPS[key], key="chip_" + key, on_click=load_example, args=(key,),
               type="primary" if active else "secondary", width="stretch")

# ----------------------------------------------------------------------------------------
# Workspace: form on the left, result panel on the right
# ----------------------------------------------------------------------------------------
left, right = st.columns([13, 10], gap="medium")

with left:
    with st.container(key="card_vitals"):
        st.html(ui.card_title("Vitals"))
        for name, label in [("age", "Age (years)"), ("glucose", "Average glucose (mg/dL)"), ("bmi", "BMI")]:
            lo, hi, step = SLIDERS[name]
            off = name == "bmi" and st.session_state["bmi_unknown"]
            c_slider, c_number = st.columns([3, 1], vertical_alignment="bottom")
            c_slider.slider(label, lo, hi, step=step, key=name + "_sl", on_change=slider_moved, args=(name,),
                            disabled=off)
            c_number.number_input(label, lo, hi, step=1.0 if name != "bmi" else 0.1, key=name,
                                  on_change=number_changed, args=(name,), disabled=off,
                                  label_visibility="collapsed")
            if name == "age" and st.session_state["age"] > 82:
                st.html(ui.range_warning("Outside the training range (ages up to 82). "
                                         "The estimate is less reliable here."))
            if name == "glucose":
                st.columns([3, 1])[0].html(ui.glucose_ticks())
                if not 55 <= st.session_state["glucose"] <= 272:
                    st.html(ui.range_warning("Outside the training range (55 to 272 mg/dL). "
                                             "The estimate is less reliable here."))
        st.toggle("BMI unknown", key="bmi_unknown")

    with st.container(key="card_conditions"):
        st.html(ui.card_title("Conditions"))
        c1, c2 = st.columns(2)
        c1.segmented_control("Hypertension", ["No", "Yes"], key="hypertension", required=True, width="stretch")
        c2.segmented_control("Heart disease", ["No", "Yes"], key="heart", required=True, width="stretch")

    with st.container(key="card_lifestyle"):
        st.html(ui.card_title("Lifestyle and background"))
        st.segmented_control("Smoking status", list(SMOKING), key="smoking", required=True, width="stretch")
        c1, c2 = st.columns(2)
        c1.selectbox("Work type", list(WORK), format_func=WORK.get, key="work")
        c2.segmented_control("Residence", ["Urban", "Rural"], key="residence", required=True, width="stretch")
        c1.segmented_control("Gender", ["Female", "Male"], key="gender", required=True, width="stretch")
        c2.segmented_control("Ever married", ["No", "Yes"], key="married", required=True, width="stretch")

    st.button("Estimate stroke risk", key="cta", type="primary", on_click=estimate, width="stretch")
    result_form = st.session_state["result"]
    if result_form is not None and result_form != current_form():
        st.caption("The profile has changed since the last estimate. Select Estimate stroke risk to update it.")

if result_form is not None:
    p, base, factors = predict_and_explain(pipeline, result_form)
else:
    p = None

with right:
    with st.container(key="result_panel"):
        st.html(ui.result_panel(p, prevalence, threshold))

# ----------------------------------------------------------------------------------------
# Why this estimate? (SHAP)
# ----------------------------------------------------------------------------------------
st.html(ui.section_title("Why this estimate?", "Each factor pushes the estimate up or down from the model's "
                         "baseline. Contributions are SHAP values on the log-odds scale."))
if p is None:
    st.html(ui.empty_explanation())
else:
    if result_form["bmi_unknown"]:
        st.html(ui.bmi_note())
    st.html(ui.factor_cards(factors[:4]))

    rows = [{"label": f["label"], "shap": f["shap"]} for f in factors[:7]]
    rest = factors[7:]
    rows.append({"label": f"{len(rest)} other factors", "shap": sum(f["shap"] for f in rest)})
    st.html(ui.waterfall(rows, base, 1 / (1 + np.exp(-base)), p))

    with st.expander("Standard SHAP waterfall plot"):
        explanation = shap.Explanation(values=np.array([f["shap"] for f in factors]), base_values=base,
                                       data=np.array([f["shown"] for f in factors]),
                                       feature_names=[f["name"] for f in factors])
        shap.plots.waterfall(explanation, max_display=10, show=False)
        fig = plt.gcf()
        st.pyplot(fig, clear_figure=True)
        plt.close(fig)
        st.caption("The same SHAP values drawn with the shap library. E[f(X)] is the model's baseline and "
                   "f(x) is this patient's output, both on the log-odds scale.")

# ----------------------------------------------------------------------------------------
# About the model
# ----------------------------------------------------------------------------------------
st.html(ui.section_title("About the model"))
st.html(ui.about(metrics, threshold))
st.html(ui.footer())
