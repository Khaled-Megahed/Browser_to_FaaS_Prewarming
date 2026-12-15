"""Safe model helpers for supplementary analyses.

The original train_eval.py supplied in the old notebook also contained a
legacy general-CV run_pipeline. That workflow is NOT the final strict-causal
Nested LOPO v3.4.1 boundary-clean audit and could overwrite or confuse the
final experimental results. This corrected file intentionally exposes only
the model factory and class-index mapping needed by the supplementary
feature-importance script. The legacy run_pipeline is not included.
"""

from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import CLASSES

CLS_TO_IDX = {label: index for index, label in enumerate(CLASSES)}


def build_models(seed=42):
    """Return the four model families used by the supplied older pipeline."""
    return {
        "LogisticRegression": Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("clf", LogisticRegression(max_iter=300, random_state=seed)),
        ]),
        "RandomForest": Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("clf", RandomForestClassifier(
                n_estimators=200,
                max_depth=14,
                min_samples_leaf=5,
                n_jobs=-1,
                random_state=seed,
            )),
        ]),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=150,
            max_depth=6,
            learning_rate=0.06,
            min_samples_leaf=50,
            l2_regularization=5.0,
            early_stopping=True,
            random_state=seed,
        ),
        "MLP": Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("clf", MLPClassifier(
                hidden_layer_sizes=(64, 32),
                alpha=1e-3,
                batch_size=256,
                max_iter=35,
                early_stopping=True,
                random_state=seed,
            )),
        ]),
    }
