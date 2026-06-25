"""Dynamic ML pipeline for Leadlens.

The whole point of this module is that it does NOT know the columns ahead of
time. Every tenant uploads a different CSV with different columns, so we can't
hardcode anything. Instead we read the tenant's `column_mapping` (saved in the
database in step 2) and build the scikit-learn pipeline from it on the fly.

`column_mapping` looks like this (column name -> role):

    {
        "idade": "numeric",
        "renda": "numeric",
        "cidade": "categorical",
        "canal": "categorical",
        "email": "ignore",
    }

Plus a separate `target_column` (e.g. "converteu") which is what we predict.

Two public functions:
  - split_features(): turns the mapping into (numeric, categorical) lists,
    dropping the target and anything marked "ignore".
  - build_pipeline(): assembles the ColumnTransformer + GradientBoosting from
    those two lists. Same code builds a 2-column or a 50-column pipeline.

Nothing here trains or saves a model yet — that's step 4. This module only
*builds* the (untrained) pipeline so it can be tested in isolation.
"""
from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Reproducible runs: same data in -> same model out. Important so a tenant who
# retrains on the same CSV doesn't see scores jump around for no reason.
RANDOM_STATE = 42


def split_features(
    column_mapping: dict[str, str],
    target_column: str,
) -> tuple[list[str], list[str]]:
    """Turn a tenant's column_mapping into (numeric, categorical) feature lists.

    The target column and any column marked "ignore" are left out — the target
    is what we predict (not an input), and "ignore" columns are things like
    email/name that carry no signal.

    Column order is preserved (dict insertion order) so the resulting pipeline
    is deterministic across runs.

    Raises ValueError if there are no usable features, because building a
    pipeline with zero columns would fail later in a much more confusing way.
    """
    numeric: list[str] = []
    categorical: list[str] = []

    for column, role in column_mapping.items():
        if column == target_column:
            continue
        if role == "numeric":
            numeric.append(column)
        elif role == "categorical":
            categorical.append(column)
        # role == "ignore" (or anything unexpected) -> skipped on purpose

    if not numeric and not categorical:
        raise ValueError(
            "Nenhuma coluna utilizável para treinar o modelo. "
            "Selecione ao menos uma característica (número ou categoria)."
        )

    return numeric, categorical


def build_pipeline(
    numeric_features: list[str],
    categorical_features: list[str],
) -> Pipeline:
    """Build an (untrained) scikit-learn pipeline from feature lists.

    Structure is always the same; only the column lists change:

        numeric    -> SimpleImputer(median) -> StandardScaler
        categorical-> SimpleImputer(most_frequent) -> OneHotEncoder(ignore)
        ColumnTransformer(both) -> GradientBoostingClassifier

    `handle_unknown="ignore"` on the encoder is what keeps scoring from blowing
    up when a brand-new category (e.g. a city not seen at training time) shows
    up later — it just encodes as all-zeros instead of raising.
    """
    transformers = []

    if numeric_features:
        numeric_branch = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("num", numeric_branch, numeric_features))

    if categorical_features:
        categorical_branch = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore")),
            ]
        )
        transformers.append(("cat", categorical_branch, categorical_features))

    if not transformers:
        raise ValueError(
            "Nenhuma característica fornecida para construir o pipeline."
        )

    preprocessor = ColumnTransformer(transformers=transformers)

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", GradientBoostingClassifier(random_state=RANDOM_STATE)),
        ]
    )
