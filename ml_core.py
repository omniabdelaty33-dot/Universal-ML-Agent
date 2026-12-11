"""Pure data / ML logic for the Universal ML Agent (no Streamlit imports, so it is unit-testable)."""
import hashlib
import io
import json
import logging
import os
import re
import time
import uuid
import warnings
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from scipy.stats import loguniform
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (
    ExtraTreesClassifier, ExtraTreesRegressor,
    HistGradientBoostingClassifier, HistGradientBoostingRegressor,
    RandomForestClassifier, RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score, average_precision_score, brier_score_loss, confusion_matrix,
    f1_score, mean_absolute_error, mean_squared_error, precision_score,
    r2_score, recall_score, roc_auc_score, roc_curve,
)
from sklearn.model_selection import (
    KFold, RandomizedSearchCV, StratifiedKFold, TimeSeriesSplit,
    cross_val_score, train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

logger = logging.getLogger("ml_agent")

APP_DIR = Path(__file__).resolve().parent
MODEL_DIR = APP_DIR / "models"
DATA_DIR = APP_DIR / "data"
REGISTRY_FILE = MODEL_DIR / "registry.json"
for _d in (MODEL_DIR, DATA_DIR):
    _d.mkdir(exist_ok=True)

MAX_ROWS = 300_000
MAX_COLS = 300
MAX_CARDINALITY = 50
MISSING_WARN = 0.40
MIN_ROWS = 30
MIN_FEEDBACK = 40
REFERENCE_SAMPLE = 2000

DEFAULT_CFG = {
    "task": "Classification", "scoring": "f1_weighted", "split": "random", "time_col": None,
    "test_size": 0.2, "seed": 42, "fast": False, "tune": False, "calibrate": False,
    "log_target": False, "refit_all": False,
}

# --------------------------- Safe file helpers ---------------------------

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _tmp_path(path):
    return path.with_name(f"{path.name}.{uuid.uuid4().hex[:8]}.tmp")


def atomic_write_text(path, text):
    tmp = _tmp_path(path)
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def atomic_write_csv(path, df, **kwargs):
    tmp = _tmp_path(path)
    df.to_csv(tmp, index=False, **kwargs)
    os.replace(tmp, path)


@contextmanager
def file_lock(target, timeout=10.0):
    """Very small cross-process lock based on an exclusive lock file."""
    lock = Path(str(target) + ".lock")
    start = time.time()
    while True:
        try:
            os.close(os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
            break
        except FileExistsError:
            if time.time() - start > timeout:  # stale lock
                lock.unlink(missing_ok=True)
                start = time.time()
            time.sleep(0.05)
    try:
        yield
    finally:
        lock.unlink(missing_ok=True)


def _json_default(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    return str(o)


def to_jsonable(obj):
    return json.loads(json.dumps(obj, default=_json_default))


def clean_metrics(d):
    out = {}
    for k, v in d.items():
        try:
            out[k] = float(v) if v is not None and np.isfinite(v) else None
        except (TypeError, ValueError):
            out[k] = None
    return out

# --------------------------- Data utilities ---------------------------

def parse_dates(df):
    out = df.copy()
    for c in out.columns:
        if out[c].dtype == object and any(h in c.lower() for h in ("date", "time")):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                parsed = pd.to_datetime(out[c], errors="coerce")
            if parsed.notna().mean() >= 0.9:
                out[c] = parsed
    return out


def load_table(name, data):
    """Read CSV/Excel bytes. Returns (DataFrame, note)."""
    lower = name.lower()
    bio = io.BytesIO(data)
    if lower.endswith(".csv"):
        df = None
        for enc in ("utf-8-sig", "cp1256", "latin-1"):
            try:
                bio.seek(0)
                df = pd.read_csv(bio, encoding=enc)
                break
            except UnicodeDecodeError:
                continue
    elif lower.endswith((".xlsx", ".xls")):
        df = pd.read_excel(bio)
    else:
        raise ValueError("Unsupported file type. Upload CSV or Excel.")
    df.columns = [str(c).strip() for c in df.columns]
    if df.columns.duplicated().any():
        dup = df.columns[df.columns.duplicated()].tolist()
        raise ValueError(f"Duplicate column names are not allowed: {dup}")
    if len(df.columns) > MAX_COLS:
        raise ValueError(f"Too many columns ({len(df.columns)}); the limit is {MAX_COLS}.")
    note = ""
    if len(df) > MAX_ROWS:
        note = f"File has {len(df):,} rows; a random sample of {MAX_ROWS:,} rows is used."
        df = df.sample(MAX_ROWS, random_state=42).reset_index(drop=True)
    return parse_dates(df), note


def clean_frame(df, target=None):
    """Returns (clean_df, report). Removes inf, duplicates and rows without a target."""
    out = df.copy()
    out.columns = [str(c).strip() for c in out.columns]
    report = {"rows_in": int(len(out))}
    out = out.replace([np.inf, -np.inf], np.nan)
    n0 = len(out)
    out = out.drop_duplicates()
    report["duplicates_removed"] = int(n0 - len(out))
    if target is not None:
        n1 = len(out)
        out = out.dropna(subset=[target])
        report["missing_target_removed"] = int(n1 - len(out))
    report["rows_out"] = int(len(out))
    return out.reset_index(drop=True), report


def describe_columns(df):
    return pd.DataFrame({
        "Column": df.columns.astype(str),
        "Type": [str(t) for t in df.dtypes],
        "Missing": df.isna().sum().values,
        "Missing %": (df.isna().mean().values * 100).round(1),
        "Unique": df.nunique(dropna=True).values,
    })


def split_feature_types(X):
    numeric = [c for c in X.columns
               if pd.api.types.is_numeric_dtype(X[c]) and not pd.api.types.is_bool_dtype(X[c])]
    categorical = [c for c in X.columns if c not in numeric]
    return numeric, categorical


def coerce_features(df, features, numeric):
    """Force the same dtypes used in training. Returns (X, problems) where problems maps
    numeric column -> number of values that could not be converted to numbers."""
    numeric = set(numeric)
    cols, problems = {}, {}
    for c in features:
        s = df[c]
        if c in numeric:
            conv = pd.to_numeric(s, errors="coerce")
            bad = int((conv.isna() & s.notna()).sum())
            if bad:
                problems[c] = bad
            cols[c] = conv
        else:
            cols[c] = s.astype(str).astype(object).where(s.notna(), np.nan)
    return pd.DataFrame(cols, index=df.index)[list(features)], problems


def suggest_targets(df):
    """Heuristic suggestions only; the user must confirm the target."""
    keywords = {"target", "label", "outcome", "result", "status", "class", "passed", "pass",
                "success", "churn", "default", "price", "sales", "score", "grade", "y"}
    n, out = len(df), []
    for col in df.columns:
        s = df[col].dropna()
        unique = s.nunique()
        if len(s) == 0 or unique < 2 or unique == n:
            continue
        tokens = set(t for t in re.split(r"[^a-z0-9]+", str(col).lower()) if t)
        score, reasons = 0, []
        if tokens & keywords:
            score += 3
            reasons.append("name looks like an outcome/label")
        ratio = unique / max(len(s), 1)
        numeric = pd.api.types.is_numeric_dtype(s)
        if not numeric and unique <= max(20, int(n * 0.2)):
            score += 2
            reasons.append("categorical with a limited number of classes")
        elif numeric and 2 <= unique <= 10 and ratio < 0.1:
            score += 1
            reasons.append("few distinct numeric values; may be a class")
        if 0.01 <= ratio <= 0.8:
            score += 1
        out.append((col, score, "; ".join(reasons) or "initial candidate"))
    return sorted(out, key=lambda x: x[1], reverse=True)


def infer_task(y):
    """Returns (task, reason)."""
    y = y.dropna()
    if y.empty:
        return "Classification", "Target is empty."
    if pd.api.types.is_bool_dtype(y) or not pd.api.types.is_numeric_dtype(y):
        return "Classification", "Non-numeric target."
    n_unique = int(y.nunique())
    if n_unique == 2:
        return "Classification", "Numeric target with exactly two values."
    is_int = bool(np.all(np.mod(y.to_numpy(dtype=float), 1) == 0))
    if is_int and n_unique <= 10:
        return "Classification", (f"Integer target with only {n_unique} distinct values "
                                  "(could be ordinal/count data; override if needed).")
    return "Regression", f"Numeric target with {n_unique} distinct values."


def screen_features(df, target):
    """Flag constant, ID-like, high-cardinality, high-missing and suspected-leakage columns."""
    sub = df.dropna(subset=[target])
    n = len(sub)
    y = sub[target]
    if pd.api.types.is_numeric_dtype(y) and not pd.api.types.is_bool_dtype(y):
        y_num = y.astype(float)
    elif y.nunique() == 2:
        y_num = pd.Series(pd.factorize(y)[0], index=y.index, dtype=float)
    else:
        y_num = None
    tname = str(target).lower()
    rows = []
    for col in df.columns:
        if col == target:
            continue
        s = sub[col]
        nun = int(s.nunique(dropna=True))
        miss = float(s.isna().mean()) if n else 1.0
        issues, exclude = [], False
        is_num = pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)
        if pd.api.types.is_datetime64_any_dtype(s):
            issues.append("datetime column (use it as the time column for a chronological split)")
            exclude = True
        elif nun <= 1:
            issues.append("constant column")
            exclude = True
        else:
            if (not pd.api.types.is_float_dtype(s) and n >= MIN_ROWS
                    and nun / max(int(s.notna().sum()), 1) > 0.95):
                issues.append("ID-like (almost every value is unique)")
                exclude = True
            elif not is_num and nun > MAX_CARDINALITY:
                issues.append(f"high cardinality ({nun} categories)")
                exclude = True
            if is_num and y_num is not None and not exclude:
                corr = s.astype(float).corr(y_num)
                if pd.notna(corr) and abs(corr) >= 0.95:
                    issues.append(f"suspected leakage (|corr| with target = {abs(corr):.2f})")
                    exclude = True
        if miss > MISSING_WARN:
            issues.append(f"{miss:.0%} missing values")
            if miss >= 0.99:
                exclude = True
        if len(tname) >= 3 and tname in str(col).lower():
            issues.append("name contains the target name; may be derived from it")
        if issues:
            rows.append({"Column": col, "Issue": "; ".join(issues),
                         "Default": "Exclude" if exclude else "Keep (check)"})
    return pd.DataFrame(rows, columns=["Column", "Issue", "Default"])

# --------------------------- Models ---------------------------

def make_preprocessor(numeric, categorical):
    transformers = []
    if numeric:
        transformers.append(("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())]), numeric))
    if categorical:
        transformers.append(("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="infrequent_if_exist", max_categories=30))]),
            categorical))
    if not transformers:
        raise ValueError("No usable feature columns were found.")
    # sparse_threshold=0 -> always dense (HistGradientBoosting cannot take sparse input)
    return ColumnTransformer(transformers, remainder="drop", sparse_threshold=0)


def candidate_models(task, fast, seed):
    n = 100 if fast else 250
    if task == "Classification":
        return {
            "Logistic Regression": LogisticRegression(max_iter=1500, class_weight="balanced"),
            "Decision Tree": DecisionTreeClassifier(random_state=seed, class_weight="balanced"),
            "Random Forest": RandomForestClassifier(n_estimators=n, random_state=seed, class_weight="balanced", n_jobs=-1),
            "Extra Trees": ExtraTreesClassifier(n_estimators=n, random_state=seed, class_weight="balanced", n_jobs=-1),
            "Hist Gradient Boosting": HistGradientBoostingClassifier(random_state=seed, class_weight="balanced"),
        }
    return {
        "Ridge Regression": Ridge(),
        "Decision Tree": DecisionTreeRegressor(random_state=seed),
        "Random Forest": RandomForestRegressor(n_estimators=n, random_state=seed, n_jobs=-1),
        "Extra Trees": ExtraTreesRegressor(n_estimators=n, random_state=seed, n_jobs=-1),
        "Hist Gradient Boosting": HistGradientBoostingRegressor(random_state=seed),
    }


def param_space(name):
    forest = {"max_depth": [None, 5, 10, 20], "min_samples_leaf": [1, 2, 5], "max_features": ["sqrt", 0.5, 1.0]}
    return {
        "Logistic Regression": {"C": loguniform(1e-2, 1e2)},
        "Ridge Regression": {"alpha": loguniform(1e-2, 1e2)},
        "Decision Tree": {"max_depth": [3, 5, 8, 12, None], "min_samples_leaf": [1, 2, 5, 10]},
        "Random Forest": forest,
        "Extra Trees": forest,
        "Hist Gradient Boosting": {"learning_rate": [0.03, 0.06, 0.1, 0.2],
                                   "max_leaf_nodes": [15, 31, 63], "l2_regularization": [0.0, 0.1, 1.0]},
    }[name]


def wrap_estimator(pipe, task, log_target):
    if task == "Regression" and log_target:
        return TransformedTargetRegressor(regressor=pipe, func=np.log1p, inverse_func=np.expm1, check_inverse=False)
    return pipe


def scoring_for(cfg):
    return "neg_root_mean_squared_error" if cfg["task"] == "Regression" else cfg.get("scoring", "f1_weighted")


def primary_metric_name(task, cfg):
    if task == "Regression":
        return "RMSE"
    return "F1 (macro)" if cfg.get("scoring") == "f1_macro" else "F1 (weighted)"


def get_classes(model):
    c = getattr(model, "classes_", None)
    if c is None and hasattr(model, "named_steps"):
        c = getattr(model.named_steps.get("model"), "classes_", None)
    return list(c) if c is not None else None


def predict_proba_safe(model, X):
    if hasattr(model, "predict_proba"):
        try:
            return model.predict_proba(X)
        except Exception:
            return None
    return None


def evaluate_model(task, y_true, pred, probabilities=None, classes=None):
    if task == "Classification":
        res = {
            "Accuracy": accuracy_score(y_true, pred),
            "Precision (weighted)": precision_score(y_true, pred, average="weighted", zero_division=0),
            "Recall (weighted)": recall_score(y_true, pred, average="weighted", zero_division=0),
            "F1 (weighted)": f1_score(y_true, pred, average="weighted", zero_division=0),
            "F1 (macro)": f1_score(y_true, pred, average="macro", zero_division=0),
        }
        if probabilities is not None and classes is not None and len(classes) == 2 and probabilities.shape[1] == 2:
            yb = (np.asarray(y_true) == classes[1]).astype(int)
            if 0 < yb.sum() < len(yb):
                p1 = probabilities[:, 1]
                try:
                    res["ROC AUC"] = roc_auc_score(yb, p1)
                    res["PR AUC"] = average_precision_score(yb, p1)
                    res["Brier Score"] = brier_score_loss(yb, p1)
                except Exception:
                    pass
        return clean_metrics(res)
    return clean_metrics({
        "RMSE": float(np.sqrt(mean_squared_error(y_true, pred))),
        "MAE": mean_absolute_error(y_true, pred),
        "R2": r2_score(y_true, pred) if len(y_true) > 1 else np.nan,
    })


def evaluate_on(model, X, y, task):
    pred = model.predict(X)
    proba = predict_proba_safe(model, X) if task == "Classification" else None
    return evaluate_model(task, y, pred, proba, get_classes(model))


def candidate_is_better(task, cfg, old, new):
    name = primary_metric_name(task, cfg)
    o, n = old.get(name), new.get(name)
    if o is None or n is None:
        return False, name, o, n
    return (n < o if task == "Regression" else n > o), name, o, n

# --------------------------- Training ---------------------------

def make_cv(task, y_train, cfg):
    seed = cfg["seed"]
    if cfg.get("split") == "time":
        return TimeSeriesSplit(n_splits=min(5, max(2, len(y_train) // 30)))
    if task == "Classification":
        folds = min(5, int(y_train.value_counts().min()))
        if folds < 2:
            raise ValueError("Some classes are too small for reliable cross-validation (need >= 2 rows per class in training).")
        return StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    folds = min(5, len(y_train))
    if folds < 2:
        raise ValueError("Not enough training rows for cross-validation.")
    return KFold(n_splits=folds, shuffle=True, random_state=seed)


def fit_candidate(X_train, y_train, cfg, cv, notes):
    """Cross-validate all models + a dummy baseline, optionally tune the winner, return fitted pipeline."""
    task, seed = cfg["task"], cfg["seed"]
    numeric, categorical = split_feature_types(X_train)
    pre = make_preprocessor(numeric, categorical)
    scoring = scoring_for(cfg)
    log_t = bool(cfg.get("log_target")) and task == "Regression" and float(y_train.min()) > -1
    if cfg.get("log_target") and task == "Regression" and not log_t:
        notes.append("Log-transform skipped: target contains values <= -1.")

    rows, fitted = [], {}
    for name, est in candidate_models(task, cfg.get("fast", False), seed).items():
        pipe = wrap_estimator(Pipeline([("preprocessor", clone(pre)), ("model", est)]), task, log_t)
        try:
            scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring=scoring, error_score="raise")
            rows.append({"Model": name, "CV score": float(np.mean(scores)), "CV std": float(np.std(scores))})
            fitted[name] = pipe
        except Exception as exc:
            logger.warning("%s failed: %s", name, exc)
            notes.append(f"{name} could not be trained: {exc}")
    if not rows:
        raise ValueError("No model could be trained. Check data types and sample size.")

    results = pd.DataFrame(rows).sort_values("CV score", ascending=False).reset_index(drop=True)
    best_name = results.loc[0, "Model"]
    best_pipe, best_params = fitted[best_name], {}
    prefix = "regressor__model__" if log_t else "model__"

    tuned = False
    if cfg.get("tune"):
        try:
            space = {prefix + k: v for k, v in param_space(best_name).items()}
            search = RandomizedSearchCV(best_pipe, space, n_iter=10 if cfg.get("fast") else 20, cv=cv,
                                        scoring=scoring, random_state=seed, error_score="raise")
            search.fit(X_train, y_train)
            results.loc[0, "Tuned CV score"] = float(search.best_score_)
            if search.best_score_ > results.loc[0, "CV score"]:
                best_pipe, tuned = search.best_estimator_, True
                best_params = {k.replace(prefix, ""): v for k, v in search.best_params_.items()}
                notes.append(f"Hyper-parameter tuning improved CV score for {best_name}.")
            else:
                notes.append("Tuning did not beat the default settings; defaults kept.")
        except Exception as exc:
            notes.append(f"Tuning failed, defaults kept: {exc}")
    if not tuned:
        best_pipe.fit(X_train, y_train)

    baseline = DummyClassifier(strategy="prior") if task == "Classification" else DummyRegressor(strategy="mean")
    try:
        bs = cross_val_score(baseline, X_train, y_train, cv=cv, scoring=scoring)
        results = pd.concat([results, pd.DataFrame([{"Model": "Baseline (dummy)", "CV score": float(np.mean(bs)),
                                                      "CV std": float(np.std(bs))}])], ignore_index=True)
    except Exception:
        pass
    baseline.fit(X_train, y_train)
    return {"best_name": best_name, "pipe": best_pipe, "results": results, "baseline": baseline,
            "params": best_params, "log_target": log_t}


def maybe_calibrate(pipe, X_train, y_train, cv, cfg):
    if cfg["task"] == "Classification" and cfg.get("calibrate") and hasattr(pipe, "predict_proba"):
        try:
            cal = CalibratedClassifierCV(clone(pipe), method="sigmoid", cv=cv)
            cal.fit(X_train, y_train)
            return cal, ("Sigmoid calibration applied on training data only. The deployed model is an "
                         "ensemble of per-fold calibrated copies, not the single pipeline that was cross-validated.")
        except Exception as exc:
            return pipe, f"Calibration failed, original model kept: {exc}"
    return pipe, "No calibration applied."


def build_diagnostics(model, X_test, y_test, cfg):
    task, seed = cfg["task"], cfg["seed"]
    d = {}
    pred = model.predict(X_test)
    if task == "Classification":
        labels = get_classes(model) or sorted(pd.unique(y_test))
        cm = confusion_matrix(y_test, pred, labels=labels)
        d["confusion"] = pd.DataFrame(cm, index=[f"True {l}" for l in labels], columns=[f"Pred {l}" for l in labels])
        proba = predict_proba_safe(model, X_test)
        if proba is not None and len(labels) == 2:
            yb = (np.asarray(y_test) == labels[1]).astype(int)
            if 0 < yb.sum() < len(yb):
                fpr, tpr, _ = roc_curve(yb, proba[:, 1])
                step = max(1, len(fpr) // 200)
                d["roc"] = pd.DataFrame({"FPR": fpr[::step], "TPR": tpr[::step]})
    else:
        yt = np.asarray(y_test, dtype=float)
        d["residuals"] = pd.DataFrame({"Predicted": pred, "Residual": yt - pred})
    try:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(X_test), size=min(len(X_test), 1000), replace=False)
        r = permutation_importance(model, X_test.iloc[idx], y_test.iloc[idx], n_repeats=5,
                                   random_state=seed, scoring=scoring_for(cfg))
        d["importance"] = (pd.DataFrame({"Feature": X_test.columns, "Importance": r.importances_mean,
                                         "Std": r.importances_std})
                           .sort_values("Importance", ascending=False).reset_index(drop=True))
    except Exception as exc:
        logger.warning("Permutation importance failed: %s", exc)
    return d


def _stratified_split(df, y, test_size, seed, task):
    strat = y if task == "Classification" and y.value_counts().min() >= 2 else None
    try:
        return train_test_split(df, test_size=test_size, random_state=seed, stratify=strat)
    except ValueError:
        return train_test_split(df, test_size=test_size, random_state=seed)


def train_agent(df, target, features, cfg):
    cfg = {**DEFAULT_CFG, **cfg}
    task, seed = cfg["task"], cfg["seed"]
    notes = []
    tc = cfg.get("time_col") if cfg["split"] == "time" else None
    if cfg["split"] == "time" and not tc:
        raise ValueError("Select a time column for a chronological split.")
    features = [f for f in features if f not in (target, tc)]
    if not features:
        raise ValueError("No feature columns selected.")

    cols = list(dict.fromkeys(features + [target] + ([tc] if tc else [])))
    sub = df[cols].copy()
    if tc:
        sub[tc] = pd.to_datetime(sub[tc], errors="coerce")
    work, report = clean_frame(sub, target)
    if tc:
        work = work.dropna(subset=[tc]).sort_values(tc, kind="stable").reset_index(drop=True)
    if len(work) < MIN_ROWS:
        raise ValueError(f"At least {MIN_ROWS} usable rows are required (found {len(work)}).")
    y = work[target]
    if task == "Classification":
        if y.nunique() < 2:
            raise ValueError("Classification needs at least two classes.")
        if y.nunique() > 100:
            raise ValueError(f"Target has {y.nunique()} distinct values; this looks like regression.")
    else:
        y = pd.to_numeric(y, errors="coerce")
        if y.isna().any():
            raise ValueError("Regression target must be numeric.")
        work[target] = y

    numeric_cols, categorical_cols = split_feature_types(work[features])
    X, _ = coerce_features(work, features, numeric_cols)

    n_test = max(1, int(round(len(work) * cfg["test_size"])))
    if cfg["split"] == "time":
        cut = len(work) - n_test
        X_train, X_test, y_train, y_test = X.iloc[:cut], X.iloc[cut:], y.iloc[:cut], y.iloc[cut:]
        notes.append("Chronological split: the most recent rows form the test set; CV uses forward-chaining folds.")
    else:
        idx_train, idx_test = _stratified_split(pd.Series(range(len(work))), y, cfg["test_size"], seed, task)
        X_train, X_test = X.iloc[idx_train.values], X.iloc[idx_test.values]
        y_train, y_test = y.iloc[idx_train.values], y.iloc[idx_test.values]
    if task == "Classification" and y_train.nunique() < 2:
        raise ValueError("Training split contains a single class.")

    cv = make_cv(task, y_train, cfg)
    fit = fit_candidate(X_train, y_train, cfg, cv, notes)
    deployed, cal_note = maybe_calibrate(fit["pipe"], X_train, y_train, cv, cfg)

    # Metrics describe exactly the model that is evaluated here (after calibration).
    test_metrics = evaluate_on(deployed, X_test, y_test, task)
    baseline_metrics = evaluate_on(fit["baseline"], X_test, y_test, task)
    diagnostics = build_diagnostics(deployed, X_test, y_test, cfg)

    final_model, refit_note = deployed, ""
    if cfg.get("refit_all"):
        try:
            final_model = clone(deployed).fit(X, y)
            refit_note = ("Final model was refit on 100% of the data after evaluation. "
                          "Test metrics come from the model trained on the training split only.")
        except Exception as exc:
            refit_note = f"Refit on all data failed; split-trained model kept: {exc}"
    if refit_note:
        notes.append(refit_note)

    metadata = to_jsonable({
        "target": target, "task": task, "best_model": fit["best_name"], "best_params": fit["params"],
        "log_target": fit["log_target"], "features": features,
        "numeric_features": numeric_cols, "categorical_features": categorical_cols,
        "classes": get_classes(final_model), "rows": len(work), "train_rows": len(X_train),
        "test_rows": len(X_test), "test_metrics": test_metrics, "baseline_metrics": baseline_metrics,
        "calibration": cal_note, "refit_all": bool(cfg.get("refit_all")), "config": cfg,
        "cleaning": report, "sklearn_version": sklearn.__version__,
        "trained_at": datetime.now().isoformat(timespec="seconds"),
    })
    reference = X_train.sample(min(REFERENCE_SAMPLE, len(X_train)), random_state=seed).reset_index(drop=True)
    snapshot = pd.concat([X, y.rename(target)], axis=1)
    return {"model": final_model, "metadata": metadata, "reference": reference, "snapshot": snapshot,
            "results": fit["results"], "test_metrics": test_metrics, "baseline_metrics": baseline_metrics,
            "diagnostics": diagnostics, "notes": notes, "cleaning": report}

# --------------------------- Registry ---------------------------

def load_registry():
    if not REGISTRY_FILE.exists():
        return []
    try:
        return json.loads(REGISTRY_FILE.read_text(encoding="utf-8"))
    except Exception:
        logger.exception("Registry unreadable; moving it aside.")
        try:
            os.replace(REGISTRY_FILE, REGISTRY_FILE.with_suffix(".corrupt.json"))
        except OSError:
            pass
        return []


def append_registry(entry):
    with file_lock(REGISTRY_FILE):
        reg = load_registry()
        reg.append(entry)
        atomic_write_text(REGISTRY_FILE, json.dumps(reg, ensure_ascii=False, indent=2, default=_json_default))


def save_model(model, metadata, reference, snapshot):
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base = f"model_{stamp}_{uuid.uuid4().hex[:6]}"
    model_path = MODEL_DIR / f"{base}.joblib"
    tmp = _tmp_path(model_path)
    joblib.dump({"model": model, "metadata": metadata, "reference": reference}, tmp, compress=3)
    os.replace(tmp, model_path)
    data_path = DATA_DIR / f"{base}_train.csv.gz"
    atomic_write_csv(data_path, snapshot, compression="gzip")
    entry = {**metadata, "model_file": model_path.name, "data_file": data_path.name,
             "sha256": sha256_file(model_path), "saved_at": stamp}
    append_registry(entry)
    return model_path, entry


def load_bundle(entry):
    """Verify checksum, then load. Returns (bundle, warnings). joblib/pickle can execute code,
    so unverified files are refused. The checksum protects against corruption or file swaps,
    not against someone who can also edit registry.json."""
    path = MODEL_DIR / Path(entry["model_file"]).name  # strip any directory parts
    if not path.exists():
        raise FileNotFoundError("Model file not found.")
    expected = entry.get("sha256")
    if not expected:
        raise ValueError("This model has no checksum (saved by an older version). Retrain it to load it safely.")
    if sha256_file(path) != expected:
        raise ValueError("Checksum mismatch: the model file was modified or corrupted. Refusing to load it.")
    warns = []
    if entry.get("sklearn_version") and entry["sklearn_version"] != sklearn.__version__:
        warns.append(f"Model was trained with scikit-learn {entry['sklearn_version']} but {sklearn.__version__} "
                     "is installed; predictions may differ or fail.")
    return joblib.load(path), warns


def load_snapshot(entry):
    name = entry.get("data_file")
    path = DATA_DIR / Path(name).name if name else None
    if not path or not path.exists():
        raise FileNotFoundError("Training snapshot not found. Retrain this model from the Build page first.")
    return pd.read_csv(path)

# --------------------------- Feedback / retraining ---------------------------

def feedback_path(meta):
    key = hashlib.sha1(json.dumps([meta["target"], sorted(meta["features"])]).encode()).hexdigest()[:10]
    return DATA_DIR / f"feedback_{key}.csv"


def archive_feedback(path):
    if path.exists():
        os.replace(path, path.with_name(f"{path.stem}_archived_{datetime.now():%Y%m%d_%H%M%S}.csv"))


def retrain_with_feedback(meta, hist, fb, old_model):
    """Train a candidate on history + half of the feedback and compare it with the current model on the
    other half of the feedback (rows that neither model has seen)."""
    cfg, task, target = {**DEFAULT_CFG, **meta["config"]}, meta["task"], meta["target"]
    features, numeric = meta["features"], meta["numeric_features"]
    fb = fb.dropna(subset=[target]).reset_index(drop=True)
    if len(fb) < MIN_FEEDBACK:
        raise ValueError(f"At least {MIN_FEEDBACK} verified feedback rows are needed (found {len(fb)}).")
    fb_train, fb_eval = _stratified_split(fb, fb[target], 0.5, cfg["seed"], task)
    keep = features + [target]
    train_df = pd.concat([hist[keep], fb_train[keep]], ignore_index=True).drop_duplicates().reset_index(drop=True)
    Xtr, _ = coerce_features(train_df, features, numeric)
    ytr = train_df[target] if task == "Classification" else pd.to_numeric(train_df[target], errors="coerce")
    notes = []
    cv = make_cv(task, ytr, cfg)
    fit = fit_candidate(Xtr, ytr, cfg, cv, notes)
    model, cal_note = maybe_calibrate(fit["pipe"], Xtr, ytr, cv, cfg)
    Xe, _ = coerce_features(fb_eval, features, numeric)
    ye = fb_eval[target] if task == "Classification" else pd.to_numeric(fb_eval[target], errors="coerce")
    new_m, old_m = evaluate_on(model, Xe, ye, task), evaluate_on(old_model, Xe, ye, task)
    better, name, o, n = candidate_is_better(task, cfg, old_m, new_m)
    snapshot = pd.concat([hist[keep], fb[keep]], ignore_index=True).drop_duplicates().reset_index(drop=True)
    metadata = to_jsonable({
        **{k: v for k, v in meta.items() if k not in ("model_file", "data_file", "sha256", "saved_at")},
        "best_model": fit["best_name"], "best_params": fit["params"], "classes": get_classes(model),
        "rows": len(snapshot), "train_rows": len(train_df), "test_rows": len(fb_eval),
        "test_metrics": new_m, "baseline_metrics": evaluate_on(fit["baseline"], Xe, ye, task),
        "evaluation": f"feedback holdout (n={len(fb_eval)})", "calibration": cal_note,
        "sklearn_version": sklearn.__version__, "parent": meta.get("model_file"),
        "trained_at": datetime.now().isoformat(timespec="seconds"),
    })
    reference = Xtr.sample(min(REFERENCE_SAMPLE, len(Xtr)), random_state=cfg["seed"]).reset_index(drop=True)
    return {"model": model, "metadata": metadata, "reference": reference, "snapshot": snapshot,
            "results": fit["results"], "old_metrics": old_m, "new_metrics": new_m, "better": better,
            "metric": name, "old_value": o, "new_value": n, "eval_rows": len(fb_eval), "notes": notes}

# --------------------------- Drift ---------------------------

def _psi(a, b):
    a = np.clip(np.asarray(a, dtype=float), 1e-6, None)
    b = np.clip(np.asarray(b, dtype=float), 1e-6, None)
    return float(np.sum((b - a) * np.log(b / a)))


def psi_numeric(reference, current, bins=10):
    ref = pd.to_numeric(reference, errors="coerce").dropna()
    cur = pd.to_numeric(current, errors="coerce").dropna()
    if len(ref) < 20 or len(cur) < 20 or ref.nunique() < 2:
        return np.nan
    inner = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))[1:-1]
    if len(inner) < 1:
        return np.nan
    a = np.bincount(np.searchsorted(inner, ref.to_numpy(), side="right"), minlength=len(inner) + 1) / len(ref)
    b = np.bincount(np.searchsorted(inner, cur.to_numpy(), side="right"), minlength=len(inner) + 1) / len(cur)
    return _psi(a, b)


def psi_categorical(reference, current):
    if len(reference) < 20 or len(current) < 20:
        return np.nan
    a = reference.astype(object).where(reference.notna(), "__missing__").astype(str).value_counts(normalize=True)
    b = current.astype(object).where(current.notna(), "__missing__").astype(str).value_counts(normalize=True)
    cats = a.index.union(b.index)
    return _psi(a.reindex(cats, fill_value=0), b.reindex(cats, fill_value=0))


def drift_report(reference, current, meta):
    numeric = meta.get("numeric_features", [])
    common = [c for c in meta["features"] if c in current.columns and c in reference.columns]
    cur, _ = coerce_features(current, common, numeric)
    rows = []
    for col in common:
        is_num = col in numeric
        v = psi_numeric(reference[col], cur[col]) if is_num else psi_categorical(reference[col], cur[col])
        diag = ("Not enough data" if pd.isna(v) else "Potential drift" if v >= 0.2
                else "Moderate shift" if v >= 0.1 else "Stable")
        rows.append({"Feature": col, "Type": "numeric" if is_num else "categorical", "PSI": v,
                     "Missing (reference)": float(reference[col].isna().mean()),
                     "Missing (current)": float(cur[col].isna().mean()), "Diagnostic": diag})
    return pd.DataFrame(rows).sort_values("PSI", ascending=False, na_position="last").reset_index(drop=True)
