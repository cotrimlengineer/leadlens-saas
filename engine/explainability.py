"""engine/explainability.py — turns a model's prediction into human reasons.

The whole selling point of Leadlens is "por que esse score?". For each lead we
run SHAP on the trained GradientBoosting model and surface the few features that
pushed the score up or down the most.

The tricky part is that the model sees TRANSFORMED features (scaled numbers,
one-hot dummies like `cidade_sp`), not the original columns. So after computing
SHAP values we aggregate them back to the original column the customer knows
("cidade"), and report each driver with the lead's actual value and whether it
*raised* or *lowered* the conversion likelihood.

Written from scratch (the template's explainability.py was never brought into
this repo) but kept deliberately small and dependency-light.
"""
from __future__ import annotations

import numpy as np

# How many drivers to show per lead. Three is enough to be useful without
# overwhelming a non-technical sales manager.
DEFAULT_TOP_K = 3


def _original_columns(preprocessor) -> list[str]:
    """Map each transformed feature (column of the SHAP matrix) to its origin.

    Walks the fitted ColumnTransformer in output order so the returned list lines
    up 1:1 with the columns of the transformed matrix:
      - numeric branch: one output per column → the column itself
      - categorical branch: one output per category → the source column repeated
    """
    cols: list[str] = []
    for name, trans, columns in preprocessor.transformers_:
        if trans in ("drop", "passthrough") or columns is None:
            continue
        if name == "cat":
            ohe = trans.named_steps["onehot"]
            for col, categories in zip(columns, ohe.categories_):
                cols.extend([col] * len(categories))
        else:  # "num" (or any future single-output-per-column branch)
            cols.extend(list(columns))
    return cols


def _positive_class_shap(shap_values) -> np.ndarray:
    """Normalize SHAP output across versions to a (n_rows, n_features) array for
    the positive class (converted = yes)."""
    if isinstance(shap_values, list):
        # Older API: [class0_array, class1_array]
        chosen = shap_values[1] if len(shap_values) > 1 else shap_values[0]
        return np.asarray(chosen)
    arr = np.asarray(shap_values)
    if arr.ndim == 3:
        # Newer API: (n_rows, n_features, n_classes)
        return arr[:, :, 1]
    return arr


def _jsonable(value):
    """Make a single cell value safe to store as JSON."""
    if value is None:
        return None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return None if np.isnan(value) else float(value)
    if isinstance(value, (int, float, str, bool)):
        return value
    return str(value)


def explain_batch(pipeline, X, top_k: int = DEFAULT_TOP_K) -> list[list[dict]]:
    """Return, for each row of X, a list of its top drivers.

    Each driver: {"feature", "value", "impact", "direction"} where direction is
    "aumenta" (raises conversion likelihood) or "reduz" (lowers it).
    """
    import shap  # imported lazily — shap is heavy and only needed at scoring time

    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]

    transformed = preprocessor.transform(X)
    if hasattr(transformed, "toarray"):  # OneHotEncoder may return a sparse matrix
        transformed = transformed.toarray()

    explainer = shap.TreeExplainer(classifier)
    shap_values = _positive_class_shap(explainer.shap_values(transformed))

    origin = _original_columns(preprocessor)

    reasons: list[list[dict]] = []
    for i in range(len(X)):
        # Sum the SHAP contributions of all dummies back onto their origin column,
        # so "cidade" gets one number instead of one per city.
        per_column: dict[str, float] = {}
        for col, contribution in zip(origin, shap_values[i]):
            per_column[col] = per_column.get(col, 0.0) + float(contribution)

        top = sorted(per_column.items(), key=lambda kv: abs(kv[1]), reverse=True)[:top_k]
        row = [
            {
                "feature": col,
                "value": _jsonable(X.iloc[i][col]),
                "impact": round(impact, 4),
                "direction": "aumenta" if impact > 0 else "reduz",
            }
            for col, impact in top
        ]
        reasons.append(row)
    return reasons
