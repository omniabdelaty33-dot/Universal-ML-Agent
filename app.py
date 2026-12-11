import io
import json
import hashlib
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split, StratifiedKFold, KFold, cross_val_score
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    mean_squared_error, mean_absolute_error, r2_score,
    roc_auc_score, brier_score_loss
)
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import (
    RandomForestClassifier, RandomForestRegressor,
    ExtraTreesClassifier, ExtraTreesRegressor,
    HistGradientBoostingRegressor, HistGradientBoostingClassifier
)

APP_DIR = Path(__file__).resolve().parent
MODEL_DIR = APP_DIR / "models"
DATA_DIR = APP_DIR / "data"
MODEL_DIR.mkdir(exist_ok=True)
DATA_DIR.mkdir(exist_ok=True)
FEEDBACK_FILE = DATA_DIR / "verified_feedback.csv"
REGISTRY_FILE = MODEL_DIR / "registry.json"

st.set_page_config(page_title="Universal ML Agent", page_icon="🤖", layout="wide")
st.title("🤖 Universal Machine Learning Agent")
st.caption("A general-purpose tabular ML workflow — no LLM required.")

# --------------------------- Data utilities ---------------------------

def read_table(file):
    name = file.name.lower()
    if name.endswith(".csv"):
        return pd.read_csv(file)
    if name.endswith((".xlsx", ".xls")):
        return pd.read_excel(file)
    raise ValueError("Unsupported file type. Upload CSV or Excel.")

def clean_frame(df, target=None):
    out = df.copy()
    out.columns = [str(c).strip() for c in out.columns]
    out = out.replace([np.inf, -np.inf], np.nan)
    out = out.drop_duplicates()
    if target is not None:
        out = out.dropna(subset=[target])
    return out

def suggest_targets(df):
    """Heuristic suggestions only; user must confirm the target."""
    suggestions = []
    n = len(df)
    for col in df.columns:
        s = df[col].dropna()
        unique = s.nunique()
        if len(s) == 0 or unique < 2 or unique == n:
            continue
        name = str(col).lower()
        score = 0
        reasons = []
        keywords = ("target", "label", "outcome", "result", "status", "class",
                    "passed", "pass", "success", "churn", "default", "price",
                    "sales", "score", "grade", "y")
        if any(k in name for k in keywords):
            score += 3
            reasons.append("اسم العمود يوحي بأنه نتيجة أو Label")
        ratio = unique / max(len(s), 1)
        if not pd.api.types.is_numeric_dtype(s) and unique <= max(20, int(n * 0.2)):
            score += 2
            reasons.append("عمود فئوي بعدد فئات محدود")
        elif pd.api.types.is_numeric_dtype(s) and 2 <= unique <= 10 and ratio < 0.1:
            score += 1
            reasons.append("قيم رقمية محدودة؛ قد يكون تصنيفًا")
        if 0.01 <= ratio <= 0.8:
            score += 1
        suggestions.append((col, score, "; ".join(reasons) or "مرشح مبدئي"))
    return sorted(suggestions, key=lambda x: x[1], reverse=True)

def infer_task(y):
    if (pd.api.types.is_object_dtype(y) or
        isinstance(y.dtype, pd.CategoricalDtype) or
        pd.api.types.is_bool_dtype(y)):
        return "Classification"
    # Numeric targets with few unique values may still be regression.
    return "Regression"

def make_preprocessor(X):
    numeric = X.select_dtypes(include=np.number).columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]
    transformers = []
    if numeric:
        num_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ])
        transformers.append(("num", num_pipe, numeric))
    if categorical:
        cat_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ])
        transformers.append(("cat", cat_pipe, categorical))
    if not transformers:
        raise ValueError("No usable feature columns were found.")
    return ColumnTransformer(transformers, remainder="drop")

def candidate_models(task):
    if task == "Classification":
        return {
            "Logistic Regression": LogisticRegression(max_iter=1500, class_weight="balanced"),
            "Decision Tree": DecisionTreeClassifier(random_state=42, class_weight="balanced"),
            "Random Forest": RandomForestClassifier(n_estimators=250, random_state=42, class_weight="balanced", n_jobs=-1),
            "Extra Trees": ExtraTreesClassifier(n_estimators=250, random_state=42, class_weight="balanced", n_jobs=-1),
            "Hist Gradient Boosting": HistGradientBoostingClassifier(random_state=42)
        }
    return {
        "Ridge Regression": Ridge(),
        "Decision Tree": DecisionTreeRegressor(random_state=42),
        "Random Forest": RandomForestRegressor(n_estimators=250, random_state=42, n_jobs=-1),
        "Extra Trees": ExtraTreesRegressor(n_estimators=250, random_state=42, n_jobs=-1),
        "Hist Gradient Boosting": HistGradientBoostingRegressor(random_state=42)
    }

def evaluate_model(task, y_true, pred, probabilities=None, classes=None):
    if task == "Classification":
        result = {
            "Accuracy": accuracy_score(y_true, pred),
            "Precision (weighted)": precision_score(y_true, pred, average="weighted", zero_division=0),
            "Recall (weighted)": recall_score(y_true, pred, average="weighted", zero_division=0),
            "F1 (weighted)": f1_score(y_true, pred, average="weighted", zero_division=0)
        }
        if probabilities is not None and len(classes) == 2:
            try:
                result["ROC AUC"] = roc_auc_score(y_true, probabilities[:, 1])
                result["Brier Score"] = brier_score_loss(y_true, probabilities[:, 1])
            except Exception:
                pass
        return result
    return {
        "RMSE": float(np.sqrt(mean_squared_error(y_true, pred))),
        "MAE": mean_absolute_error(y_true, pred),
        "R2": r2_score(y_true, pred) if len(y_true) > 1 else np.nan
    }

def save_model(model, metadata):
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_path = MODEL_DIR / f"model_{stamp}.joblib"
    joblib.dump({"model": model, "metadata": metadata}, model_path)
    registry = []
    if REGISTRY_FILE.exists():
        try:
            registry = json.loads(REGISTRY_FILE.read_text(encoding="utf-8"))
        except Exception:
            registry = []
    registry.append({**metadata, "model_file": model_path.name, "saved_at": stamp})
    REGISTRY_FILE.write_text(json.dumps(registry, ensure_ascii=False, indent=2), encoding="utf-8")
    return model_path

def load_registry():
    if not REGISTRY_FILE.exists():
        return []
    try:
        return json.loads(REGISTRY_FILE.read_text(encoding="utf-8"))
    except Exception:
        return []

def psi_numeric(reference, current, bins=10):
    """Simple PSI for numeric columns; diagnostic only, not a model-quality metric."""
    ref = pd.to_numeric(reference, errors="coerce").dropna()
    cur = pd.to_numeric(current, errors="coerce").dropna()
    if len(ref) < 20 or len(cur) < 20 or ref.nunique() < 2:
        return np.nan
    cuts = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(cuts) < 3:
        return np.nan
    cuts[0], cuts[-1] = -np.inf, np.inf
    a = np.histogram(ref, bins=cuts)[0] / len(ref)
    b = np.histogram(cur, bins=cuts)[0] / len(cur)
    a = np.clip(a, 1e-6, None)
    b = np.clip(b, 1e-6, None)
    return float(np.sum((b - a) * np.log(b / a)))

# --------------------------- Training ---------------------------

def train_agent(df, target, task, use_calibration=False):
    df = clean_frame(df, target)
    if len(df) < 30:
        raise ValueError("يفضل وجود 30 صفًا على الأقل للتدريب والتقييم.")
    X, y = df.drop(columns=[target]), df[target]
    if X.shape[1] == 0:
        raise ValueError("لا توجد Features بعد استبعاد عمود الهدف.")
    if task == "Classification" and y.nunique() < 2:
        raise ValueError("التصنيف يحتاج إلى فئتين على الأقل.")

    stratify = None
    if task == "Classification" and y.value_counts().min() >= 2:
        stratify = y
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=stratify
    )

    # Cross-validation is performed on training data only.
    if task == "Classification":
        min_class = y_train.value_counts().min()
        folds = min(5, int(min_class))
        if folds < 2:
            raise ValueError("بعض الفئات صغيرة جدًا لاستخدام Cross-Validation بشكل موثوق.")
        cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=42)
        scoring = "f1_weighted"
    else:
        folds = min(5, len(X_train))
        if folds < 2:
            raise ValueError("بيانات التدريب غير كافية لـ Cross-Validation.")
        cv = KFold(n_splits=folds, shuffle=True, random_state=42)
        scoring = "neg_root_mean_squared_error"

    preprocessor = make_preprocessor(X_train)
    rows, fitted = [], {}
    for name, estimator in candidate_models(task).items():
        pipe = Pipeline([("preprocessor", clone(preprocessor)), ("model", estimator)])
        try:
            scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring=scoring, n_jobs=None)
            rows.append({
                "Model": name,
                "CV mean": float(np.mean(scores)),
                "CV std": float(np.std(scores))
            })
            fitted[name] = pipe
        except Exception as exc:
            st.warning(f"{name}: لم ينجح التدريب: {exc}")

    if not rows:
        raise ValueError("لم ينجح تدريب أي نموذج. راجع نوع البيانات وحجم العينة.")

    results = pd.DataFrame(rows)
    best_name = results.sort_values("CV mean", ascending=False).iloc[0]["Model"]
    best_pipe = fitted[best_name]
    best_pipe.fit(X_train, y_train)

    # Final untouched holdout evaluation.
    test_pred = best_pipe.predict(X_test)
    test_proba = None
    classes = None
    if task == "Classification" and hasattr(best_pipe, "predict_proba"):
        test_proba = best_pipe.predict_proba(X_test)
        classes = best_pipe.named_steps["model"].classes_
    test_metrics = evaluate_model(task, y_test, test_pred, test_proba, classes)

    deployed_model = best_pipe
    calibration_note = "لم يتم تطبيق المعايرة."
    if task == "Classification" and use_calibration and hasattr(best_pipe, "predict_proba"):
        try:
            # Calibration uses training data only; test set remains untouched.
            calibrated = CalibratedClassifierCV(clone(fitted[best_name]), method="sigmoid", cv=cv)
            calibrated.fit(X_train, y_train)
            deployed_model = calibrated
            calibration_note = "تم تطبيق Sigmoid calibration على بيانات التدريب."
        except Exception as exc:
            calibration_note = f"تعذرت المعايرة، تم الاحتفاظ بالنموذج الأصلي: {exc}"

    metadata = {
        "target": target, "task": task, "best_model": best_name,
        "features": list(X.columns), "rows": int(len(df)),
        "test_metrics": {k: (float(v) if pd.notna(v) else None) for k, v in test_metrics.items()},
        "calibration": calibration_note,
        "trained_at": datetime.now().isoformat(timespec="seconds")
    }
    model_path = save_model(deployed_model, metadata)
    return deployed_model, X, results, test_metrics, metadata, model_path

# --------------------------- UI ---------------------------

with st.sidebar:
    st.header("Navigation")
    page = st.radio("Go to", ["Build & Predict", "Model Registry", "Feedback / Self-Learning", "Drift Check"])
    st.caption("Models are stored locally in the models/ folder.")

if page == "Build & Predict":
    uploaded = st.file_uploader("Upload historical dataset (CSV / Excel)", type=["csv", "xlsx", "xls"])
    if uploaded:
        try:
            df = read_table(uploaded)
            st.success("Dataset uploaded.")
            c1, c2, c3 = st.columns(3)
            c1.metric("Rows", len(df)); c2.metric("Columns", len(df.columns)); c3.metric("Duplicates", int(df.duplicated().sum()))
            st.subheader("Dataset preview")
            st.dataframe(df.head(20), use_container_width=True)
            info = pd.DataFrame({
                "Column": df.columns.astype(str),
                "Type": [str(x) for x in df.dtypes],
                "Missing": df.isna().sum().values,
                "Unique": df.nunique(dropna=True).values
            })
            st.subheader("Data understanding")
            st.dataframe(info, use_container_width=True)
            st.write("Missing values by column")
            st.dataframe(df.isna().sum().rename("Missing values"))

            suggestions = suggest_targets(df)
            if suggestions:
                st.subheader("Suggested target columns (heuristic)")
                st.dataframe(pd.DataFrame(suggestions, columns=["Column", "Suggestion score", "Reason"]), use_container_width=True)
            st.info("اقتراح الـTarget مبدئي فقط. لازم تختار بنفسك العمود الذي يحتوي على النتيجة التاريخية التي تريد التنبؤ بها.")

            default_target = suggestions[0][0] if suggestions else df.columns[-1]
            target = st.selectbox("Select target column", df.columns.tolist(),
                                  index=df.columns.get_loc(default_target))
            detected = infer_task(df[target].dropna())
            task_choice = st.selectbox("Problem type", ["Automatic Detection", "Classification", "Regression"])
            task = detected if task_choice == "Automatic Detection" else task_choice
            st.caption(f"Detected / selected task: {task}")
            calibrate = st.checkbox("Calibrate classification probabilities (when supported)", value=False,
                                    disabled=(task != "Classification"))
            if st.button("Clean, compare models and train", type="primary"):
                try:
                    with st.spinner("Training and evaluating models..."):
                        model, X, cv_results, test_metrics, metadata, model_path = train_agent(df, target, task, calibrate)
                    st.session_state["active_model"] = model
                    st.session_state["active_features"] = list(X.columns)
                    st.session_state["active_metadata"] = metadata
                    st.session_state["reference_data"] = X.copy()
                    st.success(f"Best model: {metadata['best_model']}")
                    st.subheader("Cross-validation comparison (training data only)")
                    st.dataframe(cv_results.sort_values("CV mean", ascending=False), use_container_width=True)
                    st.subheader("Final test-set metrics (held-out 20%)")
                    st.json(test_metrics)
                    st.caption(metadata["calibration"])
                    st.success(f"Model saved locally: {model_path.name}")
                except Exception as exc:
                    st.error(str(exc))
        except Exception as exc:
            st.error(f"Could not read dataset: {exc}")

    if "active_model" in st.session_state:
        st.divider()
        st.subheader("Predictions with active model")
        model = st.session_state["active_model"]
        features = st.session_state["active_features"]
        metadata = st.session_state["active_metadata"]
        reference = st.session_state.get("reference_data")

        with st.expander("Manual prediction"):
            values = {}
            for col in features:
                if reference is not None and pd.api.types.is_numeric_dtype(reference[col]):
                    med = pd.to_numeric(reference[col], errors="coerce").median()
                    values[col] = st.number_input(col, value=float(med) if pd.notna(med) else 0.0, key=f"manual_{col}")
                else:
                    opts = reference[col].dropna().astype(str).unique().tolist()[:300] if reference is not None else []
                    values[col] = st.selectbox(col, opts, key=f"manual_{col}") if opts else st.text_input(col, key=f"manual_{col}")
            if st.button("Predict this row"):
                one = pd.DataFrame([values], columns=features)
                pred = model.predict(one)[0]
                st.success(f"Prediction: {pred}")
                if hasattr(model, "predict_proba"):
                    try:
                        probs = model.predict_proba(one)[0]
                        classes = model.classes_
                        st.write("Class probabilities")
                        st.dataframe(pd.DataFrame({"Class": classes, "Probability": probs}), use_container_width=True)
                    except Exception as exc:
                        st.info(f"Probability output unavailable: {exc}")

        pred_file = st.file_uploader("Upload new rows without the target column", type=["csv", "xlsx", "xls"], key="batch_file")
        if pred_file:
            try:
                new_df = read_table(pred_file)
                missing = [c for c in features if c not in new_df.columns]
                if missing:
                    st.error(f"Missing required feature columns: {missing}")
                else:
                    if st.button("Generate batch predictions"):
                        batch = new_df[features].copy()
                        new_df["Predicted Result"] = model.predict(batch)
                        if hasattr(model, "predict_proba"):
                            try:
                                p = model.predict_proba(batch)
                                for i, cls in enumerate(model.classes_):
                                    new_df[f"Probability_{cls}"] = p[:, i]
                            except Exception:
                                pass
                        st.dataframe(new_df, use_container_width=True)
                        st.download_button("Download predictions CSV", new_df.to_csv(index=False).encode("utf-8-sig"),
                                           "predictions.csv", "text/csv")
            except Exception as exc:
                st.error(f"Could not process prediction file: {exc}")

elif page == "Model Registry":
    st.subheader("Saved models")
    registry = load_registry()
    if not registry:
        st.info("No saved models yet. Train a model first.")
    else:
        reg_df = pd.DataFrame(registry)
        st.dataframe(reg_df, use_container_width=True)
        selected = st.selectbox("Choose saved model", range(len(registry)),
                                format_func=lambda i: f"{registry[i].get('saved_at')} — {registry[i].get('best_model')} — {registry[i].get('target')}")
        if st.button("Load selected model"):
            entry = registry[selected]
            path = MODEL_DIR / entry["model_file"]
            if path.exists():
                bundle = joblib.load(path)
                st.session_state["active_model"] = bundle["model"]
                st.session_state["active_metadata"] = bundle["metadata"]
                st.session_state["active_features"] = bundle["metadata"]["features"]
                st.success("Model loaded into this session. Upload matching feature data to predict.")
            else:
                st.error("Model file not found.")

elif page == "Feedback / Self-Learning":
    st.subheader("Verified feedback collection")
    st.warning("لا يتعلم النظام من التوقعات غير المؤكدة. ارفع بيانات جديدة تحتوي على نفس Features بالإضافة إلى القيم الحقيقية للـTarget.")
    registry = load_registry()
    if not registry:
        st.info("Train a model first.")
    else:
        chosen = st.selectbox("Model to update", range(len(registry)),
                              format_func=lambda i: f"{registry[i].get('best_model')} | target: {registry[i].get('target')} | {registry[i].get('saved_at')}")
        meta = registry[chosen]
        feedback_file = st.file_uploader("Upload verified feedback data (CSV / Excel)", type=["csv", "xlsx", "xls"], key="feedback_file")
        if feedback_file:
            feedback = read_table(feedback_file)
            required = meta["features"] + [meta["target"]]
            missing = [c for c in required if c not in feedback.columns]
            if missing:
                st.error(f"Missing columns: {missing}")
            else:
                st.dataframe(feedback[required].head(), use_container_width=True)
                if st.button("Append verified feedback"):
                    verified = feedback[required].dropna(subset=[meta["target"]]).copy()
                    if FEEDBACK_FILE.exists():
                        old = pd.read_csv(FEEDBACK_FILE)
                        # Avoid mixing unrelated targets/features in one feedback file.
                        if set(old.columns) == set(verified.columns):
                            verified = pd.concat([old, verified], ignore_index=True).drop_duplicates()
                        else:
                            st.error("Existing feedback schema differs. Archive or rename the old feedback file first.")
                            verified = None
                    if verified is not None:
                        verified.to_csv(FEEDBACK_FILE, index=False)
                        st.success(f"Stored {len(feedback)} feedback rows. Feedback is saved, not automatically promoted.")
        if FEEDBACK_FILE.exists():
            st.caption(f"Verified feedback file: {FEEDBACK_FILE.name}")
            st.write(f"Rows collected: {len(pd.read_csv(FEEDBACK_FILE))}")
            st.info("الخطوة الآمنة التالية هي إعادة التدريب على البيانات التاريخية + Feedback، ثم مقارنة النموذج الجديد قبل اعتماده. لا يتم استبدال النموذج الحالي تلقائيًا.")

elif page == "Drift Check":
    st.subheader("Feature drift diagnostic")
    st.write("Upload a recent feature-only dataset and compare numeric feature distributions with a reference dataset from a newly trained model in this session.")
    current = st.file_uploader("Upload recent data (CSV / Excel)", type=["csv", "xlsx", "xls"], key="drift_file")
    reference = st.session_state.get("reference_data")
    if reference is None:
        st.info("Train a model in this session first to establish a reference dataset.")
    elif current:
        new = read_table(current)
        common = [c for c in reference.columns if c in new.columns]
        if not common:
            st.error("No matching feature columns.")
        else:
            rows = []
            for col in common:
                if pd.api.types.is_numeric_dtype(reference[col]) and col in new:
                    value = psi_numeric(reference[col], new[col])
                    rows.append({"Feature": col, "PSI": value,
                                 "Diagnostic": "Potential drift" if pd.notna(value) and value >= 0.2 else "No strong numeric drift signal"})
            if rows:
                st.dataframe(pd.DataFrame(rows), use_container_width=True)
                st.caption("PSI is a screening indicator only. It does not prove model performance has degraded; verify with newly observed labels.")
            else:
                st.info("No numeric features available for this PSI diagnostic.")

st.divider()
st.caption("Responsible use: predictions are estimates, not facts. Sensitive or high-impact decisions require consent, validated labels, fairness checks, and qualified human oversight.")
