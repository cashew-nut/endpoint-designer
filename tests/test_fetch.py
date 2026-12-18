"""`designer fetch` against a fake network: every host at once, each host one
request at a time, and a failure that stops nothing else."""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from urllib.parse import urlparse

import pytest
import requests

from endpoint_designer import http
from endpoint_designer.cache import Cache
from endpoint_designer.scope import get_scope
from endpoint_designer.sources.fetch import fetch_scope

FIXTURE_CACHE = Path(__file__).parent / "fixtures" / "cache"


class _NoWait(dict):
    def get(self, host, default=None):
        return 0.0


class FakeNet:
    """Answers like each source, slowly, and counts requests in flight."""

    def __init__(self, fail_host: str | None = None):
        self.fail_host = fail_host
        self.lock = threading.Lock()
        self.now: dict[str, int] = {}
        self.most: dict[str, int] = {}
        self.most_overall = 0

    def body(self, url: str, params: dict) -> bytes:
        path = urlparse(url).path
        if "label.json" in path:
            return (FIXTURE_CACHE / "openfda_label" / "dupixent.json").read_bytes()
        if "drugsfda.json" in path:
            return json.dumps({"results": [{"submissions": []}]}).encode()
        if "/studies/" in path:
            nct = path.rsplit("/", 1)[1]
            f = FIXTURE_CACHE / "ctgov" / f"{nct}.json"
            return f.read_bytes() if f.exists() else b"{}"
        if "esearch" in path:
            return json.dumps({"esearchresult": {"idlist": []}}).encode()
        if "esummary" in path:
            return json.dumps({"result": {"uids": []}}).encode()
        if path.endswith(".pdf"):
            return b"%PDF-1.4 fake"
        return b"xlsx"

    def get(self, session, url, params=None, timeout=None):
        host = urlparse(url).netloc
        with self.lock:
            self.now[host] = self.now.get(host, 0) + 1
            self.most[host] = max(self.most.get(host, 0), self.now[host])
            self.most_overall = max(self.most_overall, sum(self.now.values()))
        time.sleep(0.02)
        with self.lock:
            self.now[host] -= 1
        resp = requests.Response()
        resp.url = url
        resp.status_code = 404 if host == self.fail_host else 200
        resp._content = b"not here" if resp.status_code == 404 else self.body(url, params or {})
        return resp


@pytest.fixture
def net(monkeypatch):
    def install(**kw) -> FakeNet:
        fake = FakeNet(**kw)
        monkeypatch.setattr(http, "MIN_INTERVAL", _NoWait())
        monkeypatch.setattr(requests.Session, "get", lambda s, url, params=None, timeout=None:
                            fake.get(s, url, params, timeout))
        return fake
    return install


def test_hosts_are_fetched_at_once_and_each_host_one_request_at_a_time(net, tmp_path):
    fake = net()
    report = fetch_scope(get_scope("dupixent"), Cache(tmp_path))
    assert set(fake.most) == {"api.fda.gov", "www.ema.europa.eu", "clinicaltrials.gov", "eutils.ncbi.nlm.nih.gov",
                              "www.fda.gov"}  # www.fda.gov: the guidance
    assert all(n == 1 for n in fake.most.values()), fake.most
    assert fake.most_overall > 1
    assert any(f.startswith("ctgov/") for f in report.fetched)
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert len(manifest) == len(report.fetched)  # every file recorded, none lost between threads
    assert not list(tmp_path.rglob("*.part"))
    # A second run finds everything cached.
    again = fetch_scope(get_scope("dupixent"), Cache(tmp_path))
    assert again.fetched == [] and len(again.cached) >= len(report.fetched)


def test_one_host_failing_stops_nothing_else(net, tmp_path):
    net(fail_host="www.ema.europa.eu")
    with pytest.raises(http.FetchError, match="404"):
        fetch_scope(get_scope("dupixent"), Cache(tmp_path))
    cache = Cache(tmp_path)
    assert cache.has("openfda_label", "dupixent", "json")
    assert cache.has("ctgov", "NCT02277743", "json")  # SOLO 1, cited by the label
    assert not cache.has("ema", "medicines_report", "xlsx")
