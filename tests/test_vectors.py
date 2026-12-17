"""Full-text passages (chunks.py), embeddings (vectors.py) and the three
search modes. The embedding model is a stand-in that hashes words into a
small vector, so these run offline; the real model is fastembed's
bge-small, scored by `designer eval search` on a real build."""
from __future__ import annotations

import hashlib
import math
import re

import numpy as np
import pytest

from endpoint_designer import chunks, query, vectors

REAL_FASTEMBED = vectors.Embedder._fastembed  # the vec_db fixture swaps in a stand-in model


# ── chunking ────────────────────────────────────────────────────────────


def test_windows_cover_the_text_in_order_at_sentence_ends():
    text = " ".join(f"Sentence {i} has a few words in it." for i in range(200))
    spans = chunks.windows(text, target=50, limit=80)
    assert spans[0][0] == 0 and spans[-1][1] == len(text)
    assert all(a < b for a, b in spans) and all(spans[i][1] <= spans[i + 1][0] for i in range(len(spans) - 1))
    assert all(text[a:b].rstrip().endswith(".") for a, b in spans)
    assert all(len(text[a:b].split()) <= 80 for a, b in spans)
    # nothing lost: the windows hold every word
    assert sum(len(text[a:b].split()) for a, b in spans) == len(text.split())


def test_windows_cut_a_run_with_no_sentence_end():
    text = " ".join(["cell"] * 1000)
    spans = chunks.windows(text, target=50, limit=120)
    assert all(len(text[a:b].split()) <= 120 for a, b in spans)
    assert sum(len(text[a:b].split()) for a, b in spans) == 1000


def test_registry_chunks_keep_outcome_definitions():
    study = {"protocolSection": {
        "descriptionModule": {"briefSummary": "A study of a drug. It lasts 16 weeks."},
        "eligibilityModule": {"eligibilityCriteria": "Inclusion Criteria:\n* EASI >= 16\n* BSA >= 10%"},
        "outcomesModule": {"primaryOutcomes": [
            {"measure": "IGA 0/1", "description": "Clear or almost clear.", "timeFrame": "Week 16"},
            {"measure": "No description"}]}}}
    got = dict(chunks.registry_chunks(study))
    assert got["protocolSection.outcomesModule.primaryOutcomes[0].description"] == \
        "IGA 0/1: Clear or almost clear. [Week 16]"
    assert any(k.startswith("protocolSection.eligibilityModule") and "BSA >= 10%" in v for k, v in got.items())
    assert not any("primaryOutcomes[1]" in k for k in got)


def test_label_chunks_are_verbatim_and_located(label):
    got = list(chunks.label_chunks(label))
    assert "clinical_studies" in {loc.split(" ")[0] for loc, _ in got}  # the fixture keeps only section 14
    text = " ".join(label["clinical_studies"])
    for loc, body in got:
        if loc.startswith("clinical_studies"):
            a, b = map(int, re.search(r"chars (\d+)-(\d+)", loc).groups())
            assert text[a:b].strip() == body


def test_build_adds_full_text_passages_for_search(both_db):
    con = query.connect(both_db)
    n = dict(con.execute("""SELECT d.kind, count(*) FROM graph.passage p JOIN graph.document d USING (doc_id)
                            WHERE p.kind = 'chunk' GROUP BY 1""").fetchall())
    assert n.get("fda_label") and n.get("registry_record")
    # a regulator comment's paragraph and the search passage for it are one
    # passage, so a hit on it is the comment's own evidence
    row = con.execute("""SELECT c.passage_id, ps.locator, ps.doc_id FROM graph.comment c
                         JOIN graph.passage ps USING (passage_id) LIMIT 1""").fetchone()
    if row:
        assert con.execute("SELECT count(*) FROM graph.passage WHERE doc_id = ? AND locator = ?",
                           [row[2], row[1]]).fetchone()[0] == 1
    assert not vectors.has_embeddings(con)


def test_no_embeddings_means_keyword_search(both_db):
    con = query.connect(both_db)
    hits = query.search(con, "exacerbation", limit=3)
    assert hits.mode == "keyword" and hits.note is None and hits
    hits = query.search(con, "exacerbation", limit=3, mode="semantic")
    assert hits.mode == "keyword" and "no embeddings" in hits.note and hits


# ── embeddings, with a stand-in model ──────────────────────────────────


DIM = 64


def _hash_vector(text: str) -> np.ndarray:
    v = np.zeros(DIM, dtype=np.float32)
    for w in re.findall(r"[a-z0-9]+", text.lower()):
        v[int(hashlib.md5(w.encode()).hexdigest(), 16) % DIM] += 1.0
    n = math.sqrt(float((v * v).sum())) or 1.0
    return v / n


class _FakeModel:
    calls = 0

    def passage_embed(self, texts, batch_size=64):
        _FakeModel.calls += len(texts)
        return [_hash_vector(t) for t in texts]

    def query_embed(self, texts):
        return [_hash_vector(t) for t in texts]


@pytest.fixture(scope="module")
def vec_db(fixture_cache, tmp_path_factory):
    from endpoint_designer.build import build
    from endpoint_designer.cache import Cache
    from endpoint_designer.scope import get_scope

    mp = pytest.MonkeyPatch()
    mp.setenv("DESIGNER_EMBED_MODEL", "test/hash-64")
    mp.setattr(vectors.Embedder, "_fastembed", lambda self: _FakeModel())
    vectors._EMBEDDERS.clear()
    cache = tmp_path_factory.mktemp("veccache")
    import shutil

    shutil.copytree(fixture_cache, cache, dirs_exist_ok=True)
    db = tmp_path_factory.mktemp("vec") / "precedent.duckdb"
    build(get_scope("copd"), Cache(cache), db, offline=True, model="rules")
    yield db, cache
    mp.undo()
    vectors._EMBEDDERS.clear()


def test_build_stores_a_vector_per_passage_with_words(vec_db):
    db, _ = vec_db
    con = query.connect(db)
    meta = dict(con.execute("SELECT key, value FROM graph.meta").fetchall())
    assert meta["embed_model"] == "test/hash-64" and meta["embed_dim"] == str(DIM)
    n = con.execute("SELECT count(*) FROM graph.embedding").fetchone()[0]
    assert n > 100
    # single numbers are left to keyword search
    assert con.execute("""SELECT count(*) FROM graph.embedding JOIN graph.passage USING (passage_id)
                          WHERE kind = 'table_cell'""").fetchone()[0] == 0


def test_rebuild_embeds_only_what_is_new(vec_db, tmp_path):
    from endpoint_designer.build import build
    from endpoint_designer.cache import Cache
    from endpoint_designer.scope import get_scope

    _, cache = vec_db
    mp = pytest.MonkeyPatch()
    mp.setenv("DESIGNER_EMBED_MODEL", "test/hash-64")
    mp.setattr(vectors.Embedder, "_fastembed", lambda self: _FakeModel())
    try:
        _FakeModel.calls = 0
        build(get_scope("copd"), Cache(cache), tmp_path / "again.duckdb", offline=True, model="rules")
        assert _FakeModel.calls == 0  # every vector came from cache/embeddings.duckdb
    finally:
        mp.undo()


def test_semantic_and_hybrid_search_keep_passage_ids(vec_db, monkeypatch):
    db, _ = vec_db
    monkeypatch.setattr(vectors.Embedder, "_fastembed", lambda self: _FakeModel())
    con = query.connect(db)
    sem = query.search(con, "annualised rate of moderate or severe exacerbations", limit=5, mode="semantic")
    assert sem.mode == "semantic" and sem and all(h.match == "semantic" for h in sem)
    assert sem[0].score >= sem[-1].score
    hyb = query.search(con, "annualised rate of moderate or severe exacerbations", limit=5)
    assert hyb.mode == "hybrid" and {h.match for h in hyb} <= {"keyword", "semantic", "both"}
    for h in hyb:
        assert query.passage(con, h.passage_id)["text"] == h.text
    # filters apply to the semantic side too
    only = query.search(con, "exacerbations", limit=5, mode="semantic", product="roflumilast")
    assert only and all("Daxas" in h.products for h in only)
    # no two hits with the same text
    assert len({" ".join(h.text.lower().split()) for h in hyb}) == len(hyb)


def test_a_model_that_cannot_load_falls_back_to_keyword(vec_db, monkeypatch):
    db, _ = vec_db

    def broken(self):
        raise vectors.EmbedError("not downloaded")

    monkeypatch.setattr(vectors.Embedder, "_fastembed", broken)
    vectors._EMBEDDERS.clear()
    hits = query.search(query.connect(db), "exacerbation", limit=3)
    assert hits.mode == "keyword" and "not downloaded" in hits.note and hits
    vectors._EMBEDDERS.clear()


def test_remote_embeddings_use_the_openai_wire(monkeypatch):
    sent = {}

    class R:
        def raise_for_status(self):
            pass

        def json(self):
            return {"data": [{"index": 1, "embedding": [0.0, 1.0]}, {"index": 0, "embedding": [1.0, 0.0]}]}

    def post(url, headers, json, timeout):
        sent.update(url=url, headers=headers, body=json)
        return R()

    monkeypatch.setattr(vectors.requests, "post", post)
    e = vectors.Embedder(vectors.EmbedConfig("nomic-embed-text", "http://localhost:11434/v1", "k",
                                             "search_query: ", "search_document: "))
    assert e.documents(["a", "b"]) == [[1.0, 0.0], [0.0, 1.0]]  # put back in input order
    assert sent["url"] == "http://localhost:11434/v1/embeddings"
    assert sent["body"] == {"model": "nomic-embed-text", "input": ["search_document: a", "search_document: b"]}
    assert sent["headers"]["Authorization"] == "Bearer k"


# ── getting the local model's files ─────────────────────────────────────


def test_model_download_falls_back_to_curl_and_reports_both_failures(tmp_path, monkeypatch):
    from endpoint_designer import http

    names = [n for n, _ in vectors.model_urls(vectors.DEFAULT_MODEL)]
    assert names[0].endswith(".onnx") and "tokenizer.json" in names

    def python_fails(self, url, params=None):
        raise http.FetchError("SSLError(SSLCertVerificationError(1, '[SSL: CERTIFICATE_VERIFY_FAILED]'))")

    got = []
    monkeypatch.setattr(vectors, "PINNED", {})  # any bytes that aren't a web page pass
    monkeypatch.setattr(http.Http, "get", python_fails)
    monkeypatch.setattr(http, "curl_get", lambda url, timeout=600, info=None, bearer=None: got.append(url) or b"bytes")
    folder = vectors.download_model(vectors.DEFAULT_MODEL, tmp_path)
    assert sorted(p.name for p in folder.iterdir()) == sorted(names) and len(got) == len(names)
    assert vectors.is_complete(vectors.DEFAULT_MODEL, folder)

    def curl_fails(url, timeout=600, info=None, bearer=None):
        raise http.FetchError("curl: (56) CONNECT tunnel failed, response 403")

    monkeypatch.setattr(http, "curl_get", curl_fails)
    with pytest.raises(vectors.EmbedError) as err:
        vectors.download_model(vectors.DEFAULT_MODEL, tmp_path / "other")
    msg = str(err.value)
    assert "certificate was not trusted" in msg and "403" in msg and "--embed-urls" in msg


def test_a_proxy_page_saved_as_the_model_is_caught_and_shown(tmp_path, monkeypatch):
    """What happened on a corporate network: a 200 with an HTML page in
    place of model_optimized.onnx, which ONNX Runtime then calls an
    invalid protobuf."""
    from endpoint_designer import http

    page = (b"<!DOCTYPE html><html><head><title>Blocked</title><style>p{}</style></head>"
            b"<body><p>Access to us.aws.cdn.hf.co is blocked by your organisation's web policy.</p></body></html>")

    class Resp:
        content = page
        url = "https://us.aws.cdn.hf.co/xet-bridge-us/abc"
        headers = {"Content-Type": "text/html"}

    monkeypatch.setattr(http.Http, "get", lambda self, url, params=None: Resp())
    monkeypatch.setattr(http, "curl_get", lambda url, timeout=600, info=None, bearer=None: page)
    with pytest.raises(vectors.EmbedError) as err:
        vectors.download_model(vectors.DEFAULT_MODEL, tmp_path)
    msg = str(err.value)
    assert "a web page, not the file" in msg and "blocked by your organisation" in msg
    assert "us.aws.cdn.hf.co (text/html)" in msg and "Python:" in msg and "curl:" in msg
    assert "HF_ENDPOINT" not in msg  # the hub's own CDN is not a redirect elsewhere
    assert not (tmp_path / "BAAI__bge-small-en-v1.5" / "model_optimized.onnx").exists()
    # a wrong file already in the folder is not taken for the model
    folder = vectors.model_folder(vectors.DEFAULT_MODEL, tmp_path)
    for name, _ in vectors.model_urls(vectors.DEFAULT_MODEL):
        (folder / name).write_bytes(page)
    assert not vectors.is_complete(vectors.DEFAULT_MODEL, folder)
    assert vectors.model_urls(vectors.DEFAULT_MODEL)[0][1].endswith(
        f"/resolve/{vectors.PINNED[vectors.DEFAULT_MODEL][0]}/model_optimized.onnx")


def test_a_redirect_to_an_organisations_hub_suggests_hf_endpoint(tmp_path, monkeypatch):
    from endpoint_designer import http

    class Resp:
        content = b"<!DOCTYPE html><html><script>const guestTheme = 1</script><body>Sign in</body></html>"
        url = "https://hub.example.org/Qdrant/bge-small-en-v1.5-onnx-Q/resolve/x/model_optimized.onnx"
        headers = {"Content-Type": "text/html; charset=utf-8"}

    sent = {}
    monkeypatch.setenv("HF_TOKEN", "hf_test")
    monkeypatch.setattr(http.Http, "get", lambda self, url, params=None: sent.update(
        auth=self.session.headers.get("Authorization")) or Resp())
    monkeypatch.setattr(http, "curl_get", lambda url, timeout=600, info=None, bearer=None:
                        sent.update(bearer=bearer) or (info.update(url=Resp.url, content_type="text/html") or Resp.content))
    with pytest.raises(vectors.EmbedError) as err:
        vectors.download_model(vectors.DEFAULT_MODEL, tmp_path)
    assert "sends huggingface.co to hub.example.org" in str(err.value)
    assert "HF_ENDPOINT=https://hub.example.org" in str(err.value)
    assert sent == {"auth": "Bearer hf_test", "bearer": "hf_test"}
    monkeypatch.setenv("HF_ENDPOINT", "https://hub.example.org/")
    assert vectors.model_urls(vectors.DEFAULT_MODEL)[0][1].startswith("https://hub.example.org/Qdrant/")


def test_model_import_from_a_browser_download(tmp_path, monkeypatch):
    monkeypatch.setattr(vectors, "PINNED", {})
    downloads = tmp_path / "Downloads"
    downloads.mkdir()
    names = [n for n, _ in vectors.model_urls(vectors.DEFAULT_MODEL)]
    for n in names[1:]:
        (downloads / n).write_text("x")
    folder, missing = vectors.import_model(vectors.DEFAULT_MODEL, tmp_path / "models", downloads)
    assert missing == [names[0]]
    (downloads / names[0]).write_bytes(b"onnx")
    folder, missing = vectors.import_model(vectors.DEFAULT_MODEL, tmp_path / "models", downloads)
    assert missing == [] and vectors.is_complete(vectors.DEFAULT_MODEL, folder)


def test_model_import_finds_renamed_files_by_checksum(tmp_path):
    import hashlib

    downloads = tmp_path / "Downloads"
    downloads.mkdir()
    real = {"config.json": b'{"hidden_size": 384}', "tokenizer.json": b'{"model": {}}'}
    pinned_files = {n: (len(b), hashlib.sha256(b).hexdigest()) for n, b in real.items()}
    model = "test/pinned"
    vectors.PINNED[model] = ("rev", pinned_files)
    try:
        import unittest.mock as um

        with um.patch.object(vectors, "model_files", lambda m: ("repo/x", list(real))):
            (downloads / "config (1).json").write_bytes(real["config.json"])
            (downloads / "download").write_bytes(real["tokenizer.json"])  # name lost entirely
            (downloads / "config.json").write_bytes(b"<html>blocked</html>")  # a bad copy beside it
            folder, missing = vectors.import_model(model, tmp_path / "models", downloads)
            assert missing == []
            assert (folder / "config.json").read_bytes() == real["config.json"]
            assert (folder / "tokenizer.json").read_bytes() == real["tokenizer.json"]
    finally:
        vectors.PINNED.pop(model)


def test_offline_without_the_model_says_how_to_get_it(tmp_path, monkeypatch):
    monkeypatch.setattr(vectors.Embedder, "_fastembed", REAL_FASTEMBED)
    e = vectors.Embedder(vectors.EmbedConfig(vectors.DEFAULT_MODEL), tmp_path, offline=True)
    with pytest.raises(vectors.EmbedError) as err:
        e.query("x")
    assert "models --check" in str(err.value) and "--embed-import" in str(err.value)
