import json
from pathlib import Path

import pandas as pd
import streamlit as st

import ml_core as mc

st.set_page_config(page_title="Universal ML Agent", page_icon="🤖", layout="wide")
st.title("🤖 Universal Machine Learning Agent")
st.caption("A general-purpose tabular ML workflow — no LLM required.")

# --------------------------- UI helpers ---------------------------

def show_df(data, **kwargs):
    try:
        st.dataframe(data, width="stretch", **kwargs)
    except Exception:  # older Streamlit versions
        st.dataframe(data, use_container_width=True, **kwargs)


@st.cache_data(show_spinner=False)
def cached_load(name, data):
    return mc.load_table(name, data)


@st.cache_data(show_spinner=False)
def cached_info(df):
    return mc.describe_columns(df)


@st.cache_data(show_spinner=False)
def cached_suggestions(df):
    return mc.suggest_targets(df)


@st.cache_data(show_spinner=False)
def cached_screen(df, target):
    return mc.screen_features(df, target)


def read_upload(file):
    df, note = cached_load(file.name, file.getvalue())
    if note:
        st.warning(note)
    return df


def set_active(model, metadata, reference, model_file=None):
    st.session_state["active_model"] = model
    st.session_state["active_metadata"] = metadata
    st.session_state["reference_data"] = reference
    st.session_state["active_model_file"] = model_file
    st.session_state.pop("batch_result", None)


def model_label(e):
    return f"{e.get('saved_at')} | {e.get('best_model')} | target: {e.get('target')}"


def render_metrics(title, mapping):
    st.subheader(title)
    show_df(pd.DataFrame(mapping).rename_axis("Metric"))


def render_report(rep):
    meta = rep["metadata"]
    st.success(f"Best model: {meta['best_model']}"
               + (f" | tuned params: {meta['best_params']}" if meta.get("best_params") else ""))
    c = rep["cleaning"]
    st.info(f"Cleaning: {c['rows_in']:,} rows in → {c['rows_out']:,} used "
            f"({c['duplicates_removed']:,} duplicates and {c.get('missing_target_removed', 0):,} rows without target removed). "
            f"Train: {meta['train_rows']:,} · Test: {meta['test_rows']:,}")
    for n in rep["notes"]:
        st.warning(n)
    st.caption(meta["calibration"])
    st.subheader("Cross-validation comparison (training data only)")
    st.caption("Higher is better. For regression the score is −RMSE. The baseline is a dummy model that ignores features.")
    show_df(rep["results"])
    render_metrics("Held-out test metrics (deployed model vs. baseline)",
                   {"Model": rep["test_metrics"], "Baseline": rep["baseline_metrics"]})
    diag = rep["diagnostics"]
    tabs = st.tabs(["Feature importance", "Confusion matrix / ROC" if "confusion" in diag else "Residuals"])
    with tabs[0]:
        if "importance" in diag:
            imp = diag["importance"]
            st.bar_chart(imp.head(15).set_index("Feature")["Importance"])
            show_df(imp)
            st.caption("Permutation importance on a test sample: drop in score when a feature is shuffled.")
        else:
            st.info("Feature importance unavailable.")
    with tabs[1]:
        if "confusion" in diag:
            show_df(diag["confusion"])
            if "roc" in diag:
                st.line_chart(diag["roc"].set_index("FPR"))
        elif "residuals" in diag:
            st.scatter_chart(diag["residuals"], x="Predicted", y="Residual")

# --------------------------- Sidebar ---------------------------

with st.sidebar:
    st.header("Navigation")
    page = st.radio("Go to", ["Build & Predict", "Model Registry", "Feedback / Self-Learning", "Drift Check"])
    st.caption("Models are stored locally in the models/ folder.")
    am = st.session_state.get("active_metadata")
    if am:
        st.divider()
        st.markdown("**Active model**")
        st.write(f"{am['best_model']} → `{am['target']}` ({am['task']})")
        st.caption(f"Trained: {am.get('trained_at')}")

# --------------------------- Build & Predict ---------------------------

def dataset_section(uploaded):
    try:
        df = read_upload(uploaded)
    except Exception as exc:
        st.error(f"Could not read dataset: {exc}")
        return
    st.success("Dataset uploaded.")
    c1, c2, c3 = st.columns(3)
    c1.metric("Rows", f"{len(df):,}")
    c2.metric("Columns", len(df.columns))
    c3.metric("Duplicates", int(df.duplicated().sum()))
    st.subheader("Dataset preview")
    show_df(df.head(20))
    st.subheader("Data understanding")
    show_df(cached_info(df))

    suggestions = cached_suggestions(df)
    if suggestions:
        st.subheader("Suggested target columns (heuristic)")
        show_df(pd.DataFrame(suggestions, columns=["Column", "Suggestion score", "Reason"]))
    st.info("Target suggestions are only a starting point. Pick the column that holds the historical outcome you want to predict.")

    default_target = suggestions[0][0] if suggestions else df.columns[-1]
    target = st.selectbox("Select target column", df.columns.tolist(), index=df.columns.get_loc(default_target))
    detected, reason = mc.infer_task(df[target].dropna())
    task_choice = st.selectbox("Problem type", ["Automatic Detection", "Classification", "Regression"])
    task = detected if task_choice == "Automatic Detection" else task_choice
    st.caption(f"Task: **{task}**" + (f" — {reason}" if task_choice == "Automatic Detection" else ""))

    # Feature screening: leakage / ID / cardinality / missing
    screen = cached_screen(df, target)
    excluded = set(screen.loc[screen["Default"] == "Exclude", "Column"]) if len(screen) else set()
    if len(screen):
        st.subheader("Data quality & leakage checks")
        show_df(screen)
    default_features = [c for c in df.columns if c != target and c not in excluded]
    features = st.multiselect("Feature columns", [c for c in df.columns if c != target],
                              default=default_features, key=f"features_{target}")

    with st.expander("Training settings", expanded=False):
        a, b, c = st.columns(3)
        split = a.selectbox("Split strategy", ["random", "time"],
                            format_func=lambda s: "Random" if s == "random" else "Chronological (time-ordered data)")
        test_size = b.slider("Test size", 0.1, 0.4, 0.2, 0.05)
        seed = c.number_input("Random seed", value=42, step=1)
        time_col = None
        if split == "time":
            dt_cols = [x for x in df.columns if pd.api.types.is_datetime64_any_dtype(df[x])]
            time_col = st.selectbox("Time column", dt_cols + [x for x in df.columns if x not in dt_cols])
        d, e, f = st.columns(3)
        fast = d.checkbox("Fast mode (fewer trees)", value=False)
        tune = e.checkbox("Tune best model (RandomizedSearchCV)", value=False)
        refit_all = f.checkbox("Refit final model on all data", value=False,
                               help="Test metrics still come from the train-only model.")
        scoring = st.selectbox("Classification selection metric", ["f1_weighted", "f1_macro"],
                               disabled=(task != "Classification"),
                               help="Use f1_macro when classes are strongly imbalanced.")
        calibrate = st.checkbox("Calibrate classification probabilities", value=False, disabled=(task != "Classification"))
        can_log = task == "Regression" and pd.api.types.is_numeric_dtype(df[target]) and df[target].min() > -1
        log_target = st.checkbox("Log-transform target (skewed regression targets)", value=False, disabled=not can_log)
        save_flag = st.checkbox("Save model to registry", value=True)

    if st.button("Clean, compare models and train", type="primary"):
        cfg = {"task": task, "scoring": scoring, "split": split, "time_col": time_col, "test_size": test_size,
               "seed": int(seed), "fast": fast, "tune": tune, "calibrate": calibrate and task == "Classification",
               "log_target": log_target, "refit_all": refit_all}
        try:
            with st.spinner("Training and evaluating models..."):
                out = mc.train_agent(df, target, features, cfg)
            model_file = None
            if save_flag:
                path, entry = mc.save_model(out["model"], out["metadata"], out["reference"], out["snapshot"])
                model_file = path.name
                out["notes"].append(f"Model saved locally: {path.name}")
            set_active(out["model"], out["metadata"], out["reference"], model_file)
            st.session_state["train_report"] = out
        except Exception as exc:
            st.error(str(exc))


def prediction_section():
    model = st.session_state["active_model"]
    meta = st.session_state["active_metadata"]
    reference = st.session_state.get("reference_data")
    features, numeric = meta["features"], meta["numeric_features"]
    classes = mc.get_classes(model) or meta.get("classes")

    st.divider()
    st.subheader("Predictions with active model")
    with st.expander("Active model info"):
        st.json(meta)

    with st.expander("Manual prediction"):
        with st.form("manual_form"):
            values = {}
            for col in features:
                if col in numeric:
                    med = pd.to_numeric(reference[col], errors="coerce").median() if reference is not None else 0.0
                    values[col] = st.number_input(col, value=float(med) if pd.notna(med) else 0.0, key=f"manual_{col}")
                else:
                    opts = reference[col].dropna().astype(str).unique().tolist()[:300] if reference is not None else []
                    values[col] = st.selectbox(col, opts, key=f"manual_{col}") if opts else st.text_input(col, key=f"manual_{col}")
            submitted = st.form_submit_button("Predict this row")
        if submitted:
            one, _ = mc.coerce_features(pd.DataFrame([values]), features, numeric)
            st.success(f"Prediction: {model.predict(one)[0]}")
            proba = mc.predict_proba_safe(model, one)
            if proba is not None and classes:
                st.write("Class probabilities")
                show_df(pd.DataFrame({"Class": classes, "Probability": proba[0]}))

    pred_file = st.file_uploader("Upload new rows without the target column", type=["csv", "xlsx", "xls"], key="batch_file")
    if pred_file:
        try:
            new_df = read_upload(pred_file)
        except Exception as exc:
            st.error(f"Could not process prediction file: {exc}")
            return
        missing = [c for c in features if c not in new_df.columns]
        if missing:
            st.error(f"Missing required feature columns: {missing}")
            return
        if st.button("Generate batch predictions"):
            try:
                X, problems = mc.coerce_features(new_df, features, numeric)
                out = new_df.copy()
                out["Predicted Result"] = model.predict(X)
                proba = mc.predict_proba_safe(model, X)
                if proba is not None and classes:
                    for i, cls in enumerate(classes):
                        out[f"Probability_{cls}"] = proba[:, i]
                st.session_state["batch_result"] = {"file": pred_file.name, "df": out, "problems": problems}
            except Exception as exc:
                st.error(f"Prediction failed: {exc}")
        res = st.session_state.get("batch_result")
        if res and res["file"] == pred_file.name:
            for col, n in res["problems"].items():
                st.warning(f"Column '{col}': {n} value(s) are not numeric and were treated as missing.")
            show_df(res["df"])
            st.download_button("Download predictions CSV", res["df"].to_csv(index=False).encode("utf-8-sig"),
                               "predictions.csv", "text/csv")


if page == "Build & Predict":
    uploaded = st.file_uploader("Upload historical dataset (CSV / Excel)", type=["csv", "xlsx", "xls"])
    if uploaded:
        dataset_section(uploaded)
    if "train_report" in st.session_state:
        render_report(st.session_state["train_report"])
    if "active_model" in st.session_state:
        prediction_section()

# --------------------------- Model Registry ---------------------------

elif page == "Model Registry":
    st.subheader("Saved models")
    registry = mc.load_registry()
    if not registry:
        st.info("No saved models yet. Train a model first.")
    else:
        show_df(pd.DataFrame([{
            "Saved": e.get("saved_at"), "Model": e.get("best_model"), "Target": e.get("target"),
            "Task": e.get("task"), "Rows": e.get("rows"), "sklearn": e.get("sklearn_version"),
            "Test metrics": json.dumps(e.get("test_metrics", {})),
        } for e in registry]))
        selected = st.selectbox("Choose saved model", range(len(registry)), format_func=lambda i: model_label(registry[i]))
        entry = registry[selected]
        with st.expander("Model details"):
            st.json({k: v for k, v in entry.items() if k != "config"})
        c1, c2 = st.columns(2)
        if c1.button("Load selected model"):
            try:
                bundle, warns = mc.load_bundle(entry)
                for w in warns:
                    st.warning(w)
                set_active(bundle["model"], bundle["metadata"], bundle.get("reference"), entry["model_file"])
                st.session_state.pop("train_report", None)
                st.success("Model loaded (checksum verified). Reference data restored for manual prediction and drift checks.")
            except Exception as exc:
                st.error(str(exc))
        if c2.button("Prepare download"):
            try:
                path = mc.MODEL_DIR / Path(entry["model_file"]).name
                if not entry.get("sha256") or mc.sha256_file(path) != entry["sha256"]:
                    raise ValueError("Checksum missing or mismatched; download refused.")
                st.session_state["dl"] = (path.name, path.read_bytes())
            except Exception as exc:
                st.error(str(exc))
        dl = st.session_state.get("dl")
        if dl and dl[0] == entry["model_file"]:
            st.download_button("Download model file (.joblib)", dl[1], dl[0], "application/octet-stream")
        st.caption("Only load .joblib files you created yourself: they are pickles and can execute code when loaded.")

# --------------------------- Feedback / Self-learning ---------------------------

elif page == "Feedback / Self-Learning":
    st.subheader("Verified feedback collection")
    st.warning("The system never learns from unverified predictions. Upload new data with the same features "
               "plus the true (verified) target values.")
    registry = mc.load_registry()
    if not registry:
        st.info("Train a model first.")
    else:
        chosen = st.selectbox("Model to update", range(len(registry)), format_func=lambda i: model_label(registry[i]))
        meta = registry[chosen]
        fb_path = mc.feedback_path(meta)
        feedback_file = st.file_uploader("Upload verified feedback data (CSV / Excel)", type=["csv", "xlsx", "xls"], key="feedback_file")
        if feedback_file:
            try:
                feedback = read_upload(feedback_file)
                required = meta["features"] + [meta["target"]]
                missing = [c for c in required if c not in feedback.columns]
                if missing:
                    st.error(f"Missing columns: {missing}")
                else:
                    show_df(feedback[required].head())
                    if st.button("Append verified feedback"):
                        verified = feedback[required].dropna(subset=[meta["target"]]).drop_duplicates()
                        old = pd.read_csv(fb_path) if fb_path.exists() else pd.DataFrame(columns=required)
                        merged = pd.concat([old, verified], ignore_index=True).drop_duplicates()
                        mc.atomic_write_csv(fb_path, merged)
                        st.success(f"Added {len(merged) - len(old)} new row(s) "
                                   f"({len(feedback) - len(verified)} skipped: missing target or duplicates). "
                                   f"Total feedback rows: {len(merged)}.")
            except Exception as exc:
                st.error(f"Could not process feedback file: {exc}")

        if fb_path.exists():
            fb_all = pd.read_csv(fb_path)
            st.write(f"Verified feedback rows collected for this model schema: **{len(fb_all)}** (minimum {mc.MIN_FEEDBACK} to retrain)")
            st.info("Retraining uses history + half of the feedback and compares the candidate with the current model on "
                    "the other half (rows neither model has seen). Nothing is replaced automatically.")
            if st.button("Retrain with feedback & compare", disabled=len(fb_all) < mc.MIN_FEEDBACK):
                try:
                    with st.spinner("Retraining candidate..."):
                        bundle, warns = mc.load_bundle(meta)
                        for w in warns:
                            st.warning(w)
                        cand = mc.retrain_with_feedback(meta, mc.load_snapshot(meta), fb_all, bundle["model"])
                    st.session_state["retrain_candidate"] = {"parent": meta["model_file"], "cand": cand}
                except Exception as exc:
                    st.error(str(exc))
            rc = st.session_state.get("retrain_candidate")
            if rc and rc["parent"] == meta["model_file"]:
                cand = rc["cand"]
                for n in cand["notes"]:
                    st.warning(n)
                render_metrics(f"Comparison on {cand['eval_rows']} unseen feedback rows",
                               {"Current model": cand["old_metrics"], "Candidate": cand["new_metrics"]})
                if cand["better"]:
                    st.success(f"Candidate is better on {cand['metric']}: {cand['old_value']:.4f} → {cand['new_value']:.4f}")
                else:
                    st.warning(f"Candidate is not better on {cand['metric']} ({cand['old_value']} vs {cand['new_value']}).")
                allow = cand["better"] or st.checkbox("Promote anyway")
                if st.button("Promote candidate to new model", disabled=not allow):
                    path, _ = mc.save_model(cand["model"], cand["metadata"], cand["reference"], cand["snapshot"])
                    mc.archive_feedback(fb_path)
                    set_active(cand["model"], cand["metadata"], cand["reference"], path.name)
                    st.session_state.pop("retrain_candidate", None)
                    st.success(f"Saved and activated {path.name}. Feedback file archived; it is now part of the training snapshot.")

# --------------------------- Drift Check ---------------------------

elif page == "Drift Check":
    st.subheader("Feature drift diagnostic")
    st.write("Compare recent feature data with the reference sample stored with the active model "
             "(works for freshly trained and registry-loaded models).")
    meta = st.session_state.get("active_metadata")
    reference = st.session_state.get("reference_data")
    if meta is None or reference is None:
        st.info("Train a model or load one from the Model Registry first (older models without a reference sample must be retrained).")
    else:
        current = st.file_uploader("Upload recent data (CSV / Excel)", type=["csv", "xlsx", "xls"], key="drift_file")
        if current:
            try:
                new = read_upload(current)
                rep = mc.drift_report(reference, new, meta)
                if rep.empty:
                    st.error("No matching feature columns.")
                else:
                    show_df(rep)
                    st.caption("PSI < 0.1 stable · 0.1–0.2 moderate shift · ≥ 0.2 potential drift. PSI is a screening indicator only; "
                               "verify with newly observed labels.")
            except Exception as exc:
                st.error(f"Drift check failed: {exc}")

st.divider()
st.caption("Responsible use: predictions are estimates, not facts. Sensitive or high-impact decisions require consent, "
           "validated labels, fairness checks, and qualified human oversight.")
