# Universal ML Agent — Enhanced MVP

## Features
- CSV / Excel upload and data profiling
- Heuristic target-column suggestions (user confirms target)
- Automatic or manual classification / regression selection
- Numeric + categorical preprocessing in an sklearn Pipeline
- Model comparison using cross-validation on training data
- Untouched 20% holdout test evaluation
- Optional sigmoid probability calibration for classification
- Manual and batch predictions with class probabilities when supported
- Local model registry using Joblib + JSON metadata
- Verified-feedback collection (stored separately; never blindly auto-trained)
- Basic numeric feature-drift screening with PSI

## Run
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

## Important design notes
1. Target suggestions are heuristics, not semantic understanding. The user must confirm a target that exists as a reliable historical label.
2. If the historical dataset has no target labels, supervised prediction of that outcome is not possible. Use clustering / anomaly detection only for exploratory analysis.
3. Cross-validation chooses the model using training data only. The holdout test set is used once for final evaluation.
4. Feedback is saved as verified data but is not automatically merged into production training. A controlled retraining-and-comparison workflow should be added before promoting new models.
5. Drift metrics detect changes in feature distributions, not actual performance loss. Performance drift requires new ground-truth labels.
6. Joblib model files should only be loaded from trusted sources.
