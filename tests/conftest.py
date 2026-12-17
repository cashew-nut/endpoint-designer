from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import pytest

FIXTURE_CACHE = Path(__file__).parent / "fixtures" / "cache"

# The tests run offline: no embedding model unless a test installs a fake one
# (tests/test_vectors.py). The environment wins over a developer's .env.
os.environ["DESIGNER_EMBED_MODEL"] = "none"


@pytest.fixture(scope="session")
def fixture_cache(tmp_path_factory) -> Path:
    """A copy of the recorded payloads, laid out as a real cache."""
    root = tmp_path_factory.mktemp("cache")
    shutil.copytree(FIXTURE_CACHE, root, dirs_exist_ok=True)
    return root


@pytest.fixture(scope="session")
def label() -> dict:
    return json.loads((FIXTURE_CACHE / "openfda_label" / "dupixent.json").read_text())["results"][0]


@pytest.fixture(scope="session")
def built_db(fixture_cache, tmp_path_factory) -> Path:
    from endpoint_designer.build import build
    from endpoint_designer.cache import Cache
    from endpoint_designer.scope import get_scope

    db = tmp_path_factory.mktemp("db") / "precedent.duckdb"
    build(get_scope("dupixent"), Cache(fixture_cache), db, offline=True, model="rules")
    return db


@pytest.fixture(scope="session")
def ad_db(fixture_cache, tmp_path_factory) -> Path:
    """Every atopic dermatitis product in the scope, built offline."""
    from endpoint_designer.build import build
    from endpoint_designer.cache import Cache
    from endpoint_designer.scope import get_scope

    db = tmp_path_factory.mktemp("ad") / "precedent.duckdb"
    build(get_scope("atopic_dermatitis"), Cache(fixture_cache), db, offline=True, model="rules")
    return db


@pytest.fixture(scope="session")
def labels():
    """brand -> its recorded FDA label."""
    def read(brand: str) -> dict:
        return json.loads((FIXTURE_CACHE / "openfda_label" / f"{brand}.json").read_text())["results"][0]
    return read


@pytest.fixture(scope="session")
def both_db(fixture_cache, tmp_path_factory) -> Path:
    """Atopic dermatitis and COPD in one database, as `designer build` makes it."""
    from endpoint_designer.build import build
    from endpoint_designer.cache import Cache
    from endpoint_designer.scope import get_scopes

    db = tmp_path_factory.mktemp("both") / "precedent.duckdb"
    build(get_scopes("all"), Cache(fixture_cache), db, offline=True, model="rules")
    return db
