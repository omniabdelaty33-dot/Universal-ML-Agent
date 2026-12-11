import numpy as np
import pandas as pd
import pytest

import ml_core as mc


@pytest.fixture
def storage(tmp_path, monkeypatch):
    (tmp_path / "m").mkdir()
    (tmp_path / "d").mkdir()
    monkeypatch.setattr(mc, "MODEL_DIR", tmp_path / "m")
    monkeypatch.setattr(mc, "DATA_DIR", tmp_path / "d")
    monkeypatch.setattr(mc, "REGISTRY_FILE", tmp_path / "m" / "registry.json")
    return tmp_path


def clf_df(n=240, seed=0):
    rng = np.random.default_rng(seed)
    x1, x2 = rng.normal(size=n), rng.normal(size=n)
    cat = rng.choice(["a", "b", "c"], n)
    y = np.where(x1 + 0.5 * x2 + rng.normal(0, 0.5, n) > 0, "yes", "no")
    return pd.DataFrame({"x1": x1, "x2": x2, "cat": cat, "outcome": y})


FAST = {"fast": True}


def test_clean_frame_reports():
    df = pd.DataFrame({"a": [1, 1, 2, np.inf, 5], "y": [1, 1, 2, 3, None]})
    out, rep = mc.clean_frame(df, "y")
    assert rep["duplicates_removed"] == 1 and rep["missing_target_removed"] == 1
    assert len(out) == rep["rows_out"] == 3


def test_infer_task():
    assert mc.infer_task(pd.Series(["a", "b", "a"]))[0] == "Classification"
    assert mc.infer_task(pd.Series([0, 1, 1, 0]))[0] == "Classification"
    assert mc.infer_task(pd.Series([1, 2, 3, 4, 5] * 5))[0] == "Classification"
    assert mc.infer_task(pd.Series(np.random.default_rng(0).normal(size=100)))[0] == "Regression"


def test_psi():
    rng = np.random.default_rng(0)
    a = pd.Series(rng.normal(size=500))
    assert mc.psi_numeric(a, pd.Series(rng.normal(size=500))) < 0.1
    assert mc.psi_numeric(a, pd.Series(rng.normal(3, 1, 500))) > 0.2
    assert mc.psi_categorical(pd.Series(["a"] * 50), pd.Series(["b"] * 50)) > 0.2


def test_screen_features_flags():
    df = clf_df()
    df["id"] = range(len(df))
    df["const"] = 1
    df["leak"] = (df["outcome"] == "yes").astype(float)
    flagged = mc.screen_features(df, "outcome").set_index("Column")["Default"].to_dict()
    assert flagged["id"] == flagged["const"] == flagged["leak"] == "Exclude"
    assert "x1" not in flagged


def test_coerce_features_reports_bad_numbers():
    df = pd.DataFrame({"n": ["1", "x", "3"], "c": ["a", None, "b"]})
    X, problems = mc.coerce_features(df, ["n", "c"], ["n"])
    assert problems == {"n": 1} and X["n"].isna().sum() == 1 and X["c"].isna().sum() == 1


def test_train_classification_calibrated_and_roundtrip(storage):
    df = clf_df()
    out = mc.train_agent(df, "outcome", ["x1", "x2", "cat"], {"task": "Classification", "fast": True, "calibrate": True})
    assert out["test_metrics"]["F1 (weighted)"] > out["baseline_metrics"]["F1 (weighted)"]
    assert out["metadata"]["classes"] == ["no", "yes"]
    path, entry = mc.save_model(out["model"], out["metadata"], out["reference"], out["snapshot"])
    bundle, _ = mc.load_bundle(entry)
    X, _ = mc.coerce_features(df, entry["features"], entry["numeric_features"])
    assert len(bundle["model"].predict(X)) == len(df)
    path.write_bytes(path.read_bytes() + b"x")  # tamper
    with pytest.raises(ValueError):
        mc.load_bundle(entry)


def test_train_regression_log_target_and_time_split():
    rng = np.random.default_rng(1)
    n = 200
    df = pd.DataFrame({"x": rng.normal(size=n), "when": pd.date_range("2024-01-01", periods=n)})
    df["price"] = np.exp(1 + 0.5 * df["x"] + rng.normal(0, 0.1, n))
    out = mc.train_agent(df, "price", ["x"], {"task": "Regression", "fast": True, "log_target": True,
                                              "split": "time", "time_col": "when"})
    assert out["metadata"]["log_target"] is True
    assert out["test_metrics"]["RMSE"] is not None
    assert "residuals" in out["diagnostics"]


def test_retrain_with_feedback(storage):
    df = clf_df()
    out = mc.train_agent(df, "outcome", ["x1", "x2", "cat"], {"task": "Classification", "fast": True})
    _, entry = mc.save_model(out["model"], out["metadata"], out["reference"], out["snapshot"])
    fb = clf_df(120, seed=5)
    cand = mc.retrain_with_feedback(entry, mc.load_snapshot(entry), fb, out["model"])
    assert cand["eval_rows"] == 60 and cand["metric"] == "F1 (weighted)"
    assert cand["metadata"]["parent"] == entry["model_file"]


def test_atomic_registry_append(storage):
    mc.append_registry({"a": 1})
    mc.append_registry({"a": 2})
    assert [e["a"] for e in mc.load_registry()] == [1, 2]
