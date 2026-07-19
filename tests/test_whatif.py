"""Tests for the "E se?" simulator — engine/whatif.py + /scoring/simulador.

Engine part is pure (pipeline + train DataFrame in, dicts out). The endpoint
tests follow the test_new_leads pattern: real TestClient, fake tenant, and
`_load_scoring_inputs` patched to return a pipeline trained in-process from
the bundled sample CSV.
"""
import math
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import app.routers.scoring as scoring
from app.dependencies import get_current_tenant, get_db
from app.main import app
from engine.pipeline import split_features
from engine.trainer import train_pipeline
from engine.whatif import build_feature_specs, parse_scenario, simulate

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "app" / "static"

COLUMN_MAPPING = {
    "nome": "ignore",
    "email": "ignore",
    "origem": "categorical",
    "segmento": "categorical",
    "funcionarios": "numeric",
    "paginas_vistas": "numeric",
    "baixou_material": "categorical",
    "pediu_demo": "categorical",
    "dias_ate_resposta": "numeric",
    "fechou": "numeric",
}
TARGET = "fechou"


@pytest.fixture(scope="module")
def trained():
    df = pd.read_csv(SAMPLE_DIR / "exemplo_leads.csv")
    pipeline, _ = train_pipeline(df, COLUMN_MAPPING, TARGET)
    numeric, categorical = split_features(COLUMN_MAPPING, TARGET)
    return pipeline, df, numeric, categorical


# --- build_feature_specs -------------------------------------------------------

def test_specs_cover_every_feature(trained):
    _, df, numeric, categorical = trained
    specs = build_feature_specs(df, numeric, categorical)
    assert {s["name"] for s in specs} == set(numeric + categorical)
    by_name = {s["name"]: s for s in specs}
    assert all(by_name[c]["kind"] == "numeric" for c in numeric)
    assert all(by_name[c]["kind"] == "categorical" for c in categorical)


def test_numeric_spec_has_range_and_default(trained):
    _, df, numeric, categorical = trained
    spec = {s["name"]: s for s in build_feature_specs(df, numeric, categorical)}["funcionarios"]
    assert spec["minimum"] <= spec["default"] <= spec["maximum"]


def test_categorical_spec_options_include_default(trained):
    _, df, numeric, categorical = trained
    spec = {s["name"]: s for s in build_feature_specs(df, numeric, categorical)}["origem"]
    assert spec["options"]
    assert spec["default"] in spec["options"]


# --- parse_scenario ------------------------------------------------------------

def test_parse_accepts_comma_decimal(trained):
    _, df, numeric, categorical = trained
    row, invalid = parse_scenario({"funcionarios": "12,5"}, df, numeric, categorical)
    assert not invalid
    assert row["funcionarios"] == 12.5


def test_parse_blank_means_missing(trained):
    _, df, numeric, categorical = trained
    row, invalid = parse_scenario({}, df, numeric, categorical)
    assert not invalid
    assert math.isnan(row["funcionarios"])
    assert not isinstance(row["origem"], str)  # NaN, não string vazia


def test_parse_flags_unreadable_number(trained):
    _, df, numeric, categorical = trained
    row, invalid = parse_scenario({"funcionarios": "muitos"}, df, numeric, categorical)
    assert invalid == ["funcionarios"]


def test_parse_unknown_category_passes_through(trained):
    # handle_unknown="ignore" no encoder: valor nunca visto não pode quebrar.
    _, df, numeric, categorical = trained
    row, invalid = parse_scenario({"origem": "categoria_inedita"}, df, numeric, categorical)
    assert not invalid
    assert row["origem"] == "categoria_inedita"


# --- simulate --------------------------------------------------------------------

def _typical_form(df, numeric, categorical):
    specs = build_feature_specs(df, numeric, categorical)
    return {s["name"]: str(s["default"]) for s in specs}


def test_simulate_returns_complete_result(trained):
    pipeline, df, numeric, categorical = trained
    row, _ = parse_scenario(_typical_form(df, numeric, categorical), df, numeric, categorical)
    r = simulate(pipeline, df, numeric, categorical, row)
    assert 0.0 <= r["score"] <= 1.0
    assert r["label"] in ("hot", "warm", "cold")
    assert 0.0 <= r["percentile"] <= 100.0
    assert 0.0 <= r["typical_score"] <= 1.0
    assert 1 <= len(r["top_drivers"]) <= 3
    for d in r["top_drivers"]:
        assert d["direction"] in ("aumenta", "reduz")


def test_simulate_is_deterministic(trained):
    pipeline, df, numeric, categorical = trained
    row, _ = parse_scenario(_typical_form(df, numeric, categorical), df, numeric, categorical)
    a = simulate(pipeline, df, numeric, categorical, row)
    b = simulate(pipeline, df, numeric, categorical, row)
    assert a["score"] == b["score"]
    assert a["label"] == b["label"]


def test_simulate_handles_all_missing(trained):
    # "E se eu não souber NADA sobre o lead?" — imputers preenchem, não quebra.
    pipeline, df, numeric, categorical = trained
    row = {c: np.nan for c in numeric + categorical}
    r = simulate(pipeline, df, numeric, categorical, row)
    assert 0.0 <= r["score"] <= 1.0


# --- endpoints -------------------------------------------------------------------

class _FakeTenant:
    def __init__(self):
        self.id = uuid.uuid4()


class _FakeDataset:
    column_mapping = COLUMN_MAPPING
    target_column = TARGET
    column_labels = {"pediu_demo": "Pediu demonstração"}
    identifier_column = "nome"


@pytest.fixture
def client(trained):
    pipeline, df, _, _ = trained
    tenant = _FakeTenant()

    async def _fake_db():
        yield None  # patched _load_scoring_inputs never touches the session

    async def _fake_load(db, t):
        return object(), _FakeDataset(), pipeline, df

    app.dependency_overrides[get_current_tenant] = lambda: tenant
    app.dependency_overrides[get_db] = _fake_db
    original = scoring._load_scoring_inputs
    scoring._load_scoring_inputs = _fake_load
    with TestClient(app) as c:
        yield c
    scoring._load_scoring_inputs = original
    app.dependency_overrides.pop(get_current_tenant, None)
    app.dependency_overrides.pop(get_db, None)


def test_page_renders_form_with_friendly_labels(client):
    r = client.get("/scoring/simulador")
    assert r.status_code == 200
    assert 'name="funcionarios"' in r.text
    assert "Pediu demonstração" in r.text  # label amigável, não o nome cru
    assert "não informado" in r.text       # dá para simular a ausência
    assert "Traceback" not in r.text


def test_post_scores_scenario_and_recommends(client, trained):
    _, df, numeric, categorical = trained
    r = client.post("/scoring/simulador", data=_typical_form(df, numeric, categorical))
    assert r.status_code == 200
    assert "Resultado do cenário" in r.text
    assert "Próxima ação" in r.text
    assert "lead típico" in r.text
    assert "Traceback" not in r.text


def test_post_bad_number_is_friendly(client):
    r = client.post("/scoring/simulador", data={"funcionarios": "muitos"})
    assert r.status_code == 400
    assert "Não entendi o valor" in r.text
    assert "Traceback" not in r.text
