"""DoZeN stroke-risk model: the Week 2/3 pipeline as an importable module.

The transformer classes and build_pipeline() are copied unchanged from
DoZeN_Week3_Modelling.ipynb. They live in a module (not in a notebook) because a
joblib file stores only a *reference* to each class, so the app must be able to
import them from the same place the training script did.
"""
from functools import partial

import numpy as np
import pandas as pd
import sklearn
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.metrics import (average_precision_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42
DATA_PATH = "healthcare-dataset-stroke-data.csv"
MODEL_PATH = "model.joblib"

RAW_COLUMNS = ["gender", "age", "hypertension", "heart_disease", "ever_married", "work_type",
               "Residence_type", "avg_glucose_level", "bmi", "smoking_status"]

# Best parameters found by RandomizedSearchCV in Week 3 (Section 6), at full precision.
GB_PARAMS = dict(learning_rate=0.010558059144381517, max_depth=3, min_samples_leaf=24,
                 n_estimators=191, subsample=0.7760609974958406, random_state=RANDOM_STATE)

# Decision threshold reported in Week 3 (F1-optimal on out-of-fold training predictions).
# train_bundle() recomputes it as a check; the app uses this fixed value so that it
# flags exactly the same patients as the Week 3 notebook and the report.
WEEK3_THRESHOLD = 0.125

AGE_BINS = [-np.inf, 18, 40, 60, np.inf]
BINARY_COLS = ["hypertension", "heart_disease", "bmi_missing"]


# --------------------------------------------------------------------------------------
# Custom transformers (unchanged from the Week 2 / Week 3 notebooks)
# --------------------------------------------------------------------------------------
class AgeGroupBMIImputer(BaseEstimator, TransformerMixin):
    """Impute BMI with the training median of the patient's age band; optional missing flag."""

    def __init__(self, strategy="age_group", add_indicator=True):
        self.strategy = strategy
        self.add_indicator = add_indicator

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.global_median_ = float(X["bmi"].median())
        band = pd.cut(X["age"], AGE_BINS, labels=False)
        self.band_medians_ = X.groupby(band)["bmi"].median().to_dict()
        return self

    def transform(self, X):
        X = pd.DataFrame(X).copy()
        missing = X["bmi"].isna()
        if self.add_indicator:
            X["bmi_missing"] = missing.astype(int)
        if self.strategy == "age_group":
            fill = pd.cut(X["age"], AGE_BINS, labels=False).map(self.band_medians_)
            fill = fill.astype(float).fillna(self.global_median_)
        else:
            fill = pd.Series(self.global_median_, index=X.index)
        X.loc[missing, "bmi"] = fill[missing]
        return X


class StrokeFeatureEngineer(BaseEstimator, TransformerMixin):
    """Domain features. Centring constants are learned in fit(), i.e. on the training fold only."""

    def __init__(self, merge_rare_work=False, age_poly=False, interactions=False,
                 centre=True, log_glucose=False, glucose_bands=False):
        self.merge_rare_work = merge_rare_work
        self.age_poly = age_poly
        self.interactions = interactions
        self.centre = centre
        self.log_glucose = log_glucose
        self.glucose_bands = glucose_bands

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.age_mean_ = float(X["age"].mean()) if self.centre else 0.0
        self.glu_mean_ = float(X["avg_glucose_level"].mean()) if self.centre else 0.0
        return self

    def transform(self, X):
        X = pd.DataFrame(X).copy()
        age_c = X["age"] - self.age_mean_
        glu_c = X["avg_glucose_level"] - self.glu_mean_
        if self.merge_rare_work:
            X["work_type"] = X["work_type"].replace({"Never_worked": "children"})
        if self.age_poly:
            X["age_c_sq"] = age_c ** 2
        if self.interactions:
            X["age_x_hypertension"] = age_c * X["hypertension"]
            X["age_x_heart_disease"] = age_c * X["heart_disease"]
            X["age_x_glucose"] = age_c * glu_c
        if self.glucose_bands:
            X["glucose_band"] = pd.cut(X["avg_glucose_level"], [-np.inf, 140, 200, np.inf], right=False,
                                       labels=["normal", "prediabetic", "diabetic"]).astype(object)
        if self.log_glucose:
            X["log_glucose"] = np.log(X["avg_glucose_level"])
            X = X.drop(columns="avg_glucose_level")
        return X


class SmokingKNNImputer(BaseEstimator, TransformerMixin):
    """Option B from Week 2 (disabled in the final pipeline): k-NN imputation of 'Unknown' smoking status."""

    def __init__(self, n_neighbors=15, enabled=True):
        self.n_neighbors = n_neighbors
        self.enabled = enabled

    def _design(self, X):
        d = pd.DataFrame({"age": (X["age"] - self.age_mu_) / self.age_sd_,
                          "married": (X["ever_married"] == "Yes").astype(float)})
        for lvl in self.work_levels_:
            d["wt_" + lvl] = (X["work_type"] == lvl).astype(float)
        return d.to_numpy()

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        if not self.enabled:
            return self
        self.age_mu_, self.age_sd_ = X["age"].mean(), X["age"].std()
        self.work_levels_ = sorted(X["work_type"].unique())
        known = X["smoking_status"] != "Unknown"
        self.knn_ = KNeighborsClassifier(n_neighbors=self.n_neighbors).fit(
            self._design(X[known]), X.loc[known, "smoking_status"])
        return self

    def transform(self, X):
        X = pd.DataFrame(X).copy()
        if not self.enabled:
            return X
        unk = X["smoking_status"] == "Unknown"
        if unk.any():
            X.loc[unk, "smoking_status"] = self.knn_.predict(self._design(X[unk]))
        return X


def continuous_columns(X):
    return [c for c in X.select_dtypes(include="number").columns if c not in BINARY_COLS]


def binary_columns(X):
    return [c for c in BINARY_COLS if c in X.columns]


def categorical_columns(X):
    return list(X.select_dtypes(exclude="number").columns)


def make_preprocessor():
    num = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    binr = Pipeline([("impute", SimpleImputer(strategy="most_frequent"))])
    cat = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(drop="if_binary", handle_unknown="ignore", sparse_output=False))])
    return ColumnTransformer([("num", num, continuous_columns),
                              ("bin", binr, binary_columns),
                              ("cat", cat, categorical_columns)],
                             verbose_feature_names_out=False).set_output(transform="pandas")


mi_score = partial(mutual_info_classif, random_state=RANDOM_STATE)


def build_pipeline(model, interactions=True):
    """The final Week 2 pipeline; only the estimator changes."""
    return Pipeline([
        ("bmi", AgeGroupBMIImputer(strategy="age_group", add_indicator=True)),
        ("smoking", SmokingKNNImputer(enabled=False)),
        ("features", StrokeFeatureEngineer(merge_rare_work=True, age_poly=True, interactions=interactions,
                                           centre=True, log_glucose=True, glucose_bands=True)),
        ("preprocess", make_preprocessor()),
        ("select", SelectKBest(mi_score, k=15).set_output(transform="pandas")),
        ("model", model),
    ])


# --------------------------------------------------------------------------------------
# Data, training and the input row for the app
# --------------------------------------------------------------------------------------
def load_data(path=DATA_PATH):
    """Same cleaning and the same stratified 80/20 split as Weeks 2 and 3."""
    raw = pd.read_csv(path, na_values=["N/A"])
    df = raw.drop(columns="id")
    df = df[df["gender"] != "Other"].reset_index(drop=True)
    for c in df.select_dtypes(exclude="number").columns:
        df[c] = df[c].astype(object)
    X, y = df.drop(columns="stroke"), df["stroke"]
    return train_test_split(X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE)


def f1_threshold(y_true, proba):
    """Probability threshold that maximises the stroke-class F1 (Week 3, Section 8)."""
    prec, rec, thr = precision_recall_curve(y_true, proba)
    f1 = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-12, None)
    return float(thr[int(np.argmax(f1))])


def train_bundle(path=DATA_PATH):
    """Refit the Week 3 best model (tuned Gradient Boosting) and return everything the app needs."""
    X_train, X_test, y_train, y_test = load_data(path)
    pipe = build_pipeline(GradientBoostingClassifier(**GB_PARAMS))

    # decision threshold from out-of-fold training predictions (never from the test set)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    oof = np.zeros(len(y_train))
    for tr, va in cv.split(X_train, y_train):
        m = clone(pipe).fit(X_train.iloc[tr], y_train.iloc[tr])
        oof[va] = m.predict_proba(X_train.iloc[va])[:, 1]
    oof_threshold = f1_threshold(y_train, oof)
    threshold = WEEK3_THRESHOLD

    pipe.fit(X_train, y_train)
    p_test = pipe.predict_proba(X_test)[:, 1]
    y_hat = (p_test >= threshold).astype(int)
    metrics = {"cv_pr_auc": float(average_precision_score(y_train, oof)),
               "test_pr_auc": float(average_precision_score(y_test, p_test)),
               "test_roc_auc": float(roc_auc_score(y_test, p_test)),
               "test_recall": float(recall_score(y_test, y_hat)),
               "test_precision": float(precision_score(y_test, y_hat)),
               "test_strokes": int(y_test.sum()), "test_strokes_caught": int((y_hat[y_test == 1]).sum()),
               "test_false_alarms": int((y_hat[y_test == 0]).sum()),
               "oof_threshold_recomputed": oof_threshold,
               "n_train": int(len(y_train)), "n_test": int(len(y_test))}
    return {"pipeline": pipe, "threshold": threshold, "prevalence": float(y_train.mean()),
            "metrics": metrics, "model_name": "Gradient Boosting (RandomizedSearchCV)",
            "sklearn_version": sklearn.__version__}


def make_input_frame(age, gender, hypertension, heart_disease, ever_married, work_type,
                     residence_type, avg_glucose_level, bmi, smoking_status):
    """One raw patient row with the same columns and dtypes as the training data. bmi=None means missing."""
    row = pd.DataFrame({
        "gender": [gender], "age": [float(age)], "hypertension": [int(hypertension)],
        "heart_disease": [int(heart_disease)], "ever_married": [ever_married], "work_type": [work_type],
        "Residence_type": [residence_type], "avg_glucose_level": [float(avg_glucose_level)],
        "bmi": [np.nan if bmi is None else float(bmi)], "smoking_status": [smoking_status]})[RAW_COLUMNS]
    for c in ["gender", "ever_married", "work_type", "Residence_type", "smoking_status"]:
        row[c] = row[c].astype(object)
    return row
