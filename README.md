# Stroke risk explainer (team DoZeN)

Streamlit app for the MSc Machine Learning group project. It takes a patient profile,
returns the predicted stroke probability from the Week 3 best model (tuned Gradient
Boosting inside the Week 2 scikit-learn Pipeline) and shows a SHAP waterfall explanation.

Educational demo only, not a medical device.

## Files

| File | Purpose |
|---|---|
| `app.py` | The Streamlit app: widgets, prediction and SHAP values |
| `ui.py` | The visual design: colour tokens, CSS and HTML blocks |
| `.streamlit/config.toml` | Light and dark theme |
| `stroke_model.py` | Custom transformers, the Pipeline, training and input helpers |
| `train_model.py` | Refits the model and writes `model.joblib` |
| `model.joblib` | Saved Pipeline, decision threshold and test metrics |
| `healthcare-dataset-stroke-data.csv` | Stroke Prediction Dataset (fedesoriano, Kaggle); used by `train_model.py` and as a fallback if `model.joblib` cannot be loaded |
| `requirements.txt` | Pinned library versions (same as the Week 3 notebook) |

## Run locally

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## Retrain

```
python train_model.py
```

The script prints the test metrics next to the Week 3 values so you can confirm the
saved model is the same one as in the notebook.
