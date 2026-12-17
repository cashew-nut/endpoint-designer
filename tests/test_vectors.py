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
    mp.setenv("DESIGNER_EMBED_BACKEND", "fastembed")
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
    mp.setenv("DESIGNER_EMBED_BACKEND", "fastembed")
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
    import random
    import time

    from endpoint_designer import llm

    sent = []

    def post(session, url, body, timeout, headers):
        sent.append(dict(url=url, headers=headers, body=body))
        time.sleep(random.uniform(0, 0.02))  # batches come back out of order
        # Each batch's rows in reverse, with their index: put back in input order.
        return {"data": [{"index": i, "embedding": [float(len(t)), float(i)]}
                         for i, t in reversed(list(enumerate(body["input"])))]}

    monkeypatch.setattr(llm, "_post", post)
    e = vectors.Embedder(vectors.EmbedConfig("nomic-embed-text", "http://localhost:11434/v1", "k",
                                             "search_query: ", "search_document: "))
    assert e.documents(["a", "b"]) == [[18.0, 0.0], [18.0, 1.0]]
    assert sent[0]["url"] == "http://localhost:11434/v1/embeddings"
    assert sent[0]["body"] == {"model": "nomic-embed-text", "input": ["search_document: a", "search_document: b"]}
    assert sent[0]["headers"]["Authorization"] == "Bearer k"
    # Many batches, several in flight, in order.
    texts = ["x" * n for n in range(vectors.BATCH * 3 + 5)]
    e = vectors.Embedder(vectors.EmbedConfig("m", "https://embed.example.net/v1", concurrency=4))
    assert [v[0] for v in e.documents(texts)] == [float(len(t)) for t in texts]


def test_embedding_concurrency_setting():
    assert vectors._concurrency("", "http://localhost:11434/v1") == 1
    assert vectors._concurrency("", "https://embed.example.net/v1") == 4
    assert vectors._concurrency("8", "http://localhost:11434/v1") == 8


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
        auth=self.headers.get("Authorization")) or Resp())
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


# ── sentence-transformers models (Qwen3-Embedding, EmbeddingGemma) ──────


def test_engine_follows_the_model():
    assert vectors.EmbedConfig(vectors.DEFAULT_MODEL).engine == "fastembed"
    assert vectors.EmbedConfig("Qwen/Qwen3-Embedding-0.6B").engine == "sentence-transformers"
    assert vectors.EmbedConfig(vectors.DEFAULT_MODEL, path="/models/bge").engine == "sentence-transformers"
    assert vectors.EmbedConfig("google/embeddinggemma-2", backend="fastembed").engine == "fastembed"
    assert "local, sentence-transformers" in vectors.EmbedConfig("google/embeddinggemma-2").describe()


def test_model_path_from_env(monkeypatch, tmp_path):
    monkeypatch.setenv("DESIGNER_EMBED_MODEL", "Qwen/Qwen3-Embedding-0.6B")
    monkeypatch.setenv("DESIGNER_EMBED_MODEL_PATH", str(tmp_path))
    monkeypatch.delenv("DESIGNER_EMBED_BACKEND", raising=False)
    cfg = vectors.config()
    assert cfg.path == str(tmp_path) and cfg.engine == "sentence-transformers"


REPO = {
    "config.json": b'{"model_type": "qwen3"}',
    "modules.json": b"[]",
    "1_Pooling/config.json": b"{}",
    "chat_template.jinja": b"{{ messages }}",  # starts with { but is not a page
    "model.safetensors": b"\x00weights" * 100,
}


def _hub(files: dict[str, bytes], extra=()):
    siblings = [{"rfilename": p, "size": len(b), **({"lfs": {"sha256": hashlib.sha256(b).hexdigest()}}
                                                     if p.endswith(".safetensors") else {})}
                for p, b in files.items()]
    siblings += [{"rfilename": p, "size": 1} for p in extra]
    return {"sha": "c0ffee", "siblings": siblings}


def _fake_get(monkeypatch, routes: dict[str, bytes], seen: list):
    from endpoint_designer import http

    class Resp:
        def __init__(self, url, body):
            self.url, self.content, self.headers = url, body, {"Content-Type": "application/octet-stream"}

    def get(self, url, params=None):
        seen.append(url)
        for tail, body in routes.items():
            if url.endswith(tail):
                return Resp(url, body)
        raise RuntimeError(f"404 {url}")

    monkeypatch.setattr(http.Http, "get", get)
    monkeypatch.setattr(http, "curl_get", lambda url, timeout=600, info=None, bearer=None: (_ for _ in ()).throw(
        RuntimeError("curl: not here")))


def test_download_repo_gets_the_published_files_checked(tmp_path, monkeypatch):
    import json

    seen: list[str] = []
    info = _hub(REPO, extra=("README.md", ".gitattributes", "onnx/model.onnx", "pytorch_model.bin"))
    routes = {"/api/models/Qwen/Qwen3-Embedding-0.6B/revision/main?blobs=true": json.dumps(info).encode()}
    routes |= {f"/resolve/c0ffee/{p}": b for p, b in REPO.items()}
    _fake_get(monkeypatch, routes, seen)
    folder = vectors.download_repo("Qwen/Qwen3-Embedding-0.6B", tmp_path)
    assert folder == tmp_path / "Qwen__Qwen3-Embedding-0.6B"
    assert {p for p in REPO} == {str(f.relative_to(folder)) for f in folder.rglob("*")
                                  if f.is_file() and f.name != vectors.COMPLETE}
    assert all(u.startswith("https://huggingface.co/") for u in seen)
    assert not any(s in u for u in seen for s in ("README", "onnx/", ".bin"))
    assert vectors.repo_complete(folder)
    seen.clear()
    vectors.download_repo("Qwen/Qwen3-Embedding-0.6B", tmp_path)
    assert len(seen) == 1  # only the listing: every file is already there
    (folder / "model.safetensors").write_bytes(b"short")
    assert not vectors.repo_complete(folder)


def test_download_repo_rejects_changed_files_and_pages(tmp_path, monkeypatch):
    import json

    monkeypatch.setenv("HF_ENDPOINT", "https://hub.example.org/hf/")
    info = _hub(REPO)
    seen: list[str] = []
    tampered = b"\x01weights" * 100  # same size, other bytes
    routes = {"/revision/main?blobs=true": json.dumps(info).encode(),
              **{f"/resolve/c0ffee/{p}": b for p, b in REPO.items() if p != "model.safetensors"},
              "/resolve/c0ffee/model.safetensors": tampered}
    _fake_get(monkeypatch, routes, seen)
    with pytest.raises(vectors.EmbedError, match="SHA-256 differs"):
        vectors.download_repo("google/embeddinggemma-2", tmp_path)
    assert seen[0] == "https://hub.example.org/hf/api/models/google/embeddinggemma-2/revision/main?blobs=true"
    assert not vectors.repo_complete(tmp_path / "google__embeddinggemma-2")
    routes["/revision/main?blobs=true"] = b"<!DOCTYPE html><html><body>Sign in to continue</body></html>"
    with pytest.raises(vectors.EmbedError) as err:
        vectors.download_repo("google/embeddinggemma-2", tmp_path)
    assert "a web page" in str(err.value) and "Sign in" in str(err.value)
    assert "DESIGNER_EMBED_MODEL_PATH" in str(err.value)


class _FakeST:
    """A sentence-transformers model: its own query and document prompts."""
    max_seq_length = 32768

    def encode_query(self, texts, **kw):
        return np.array([_hash_vector("query " + t) for t in texts])

    def encode_document(self, texts, **kw):
        assert kw["normalize_embeddings"] and kw["batch_size"] == vectors.ST_BATCH
        return np.array([_hash_vector(t) for t in texts])


def test_sentence_transformers_engine_and_offline(tmp_path, monkeypatch):
    cfg = vectors.EmbedConfig("Qwen/Qwen3-Embedding-0.6B")
    e = vectors.Embedder(cfg, tmp_path)
    monkeypatch.setattr(e, "_st", lambda: _FakeST())
    assert e.documents(["itch"])[0] == pytest.approx(_hash_vector("itch"))
    assert e.query("itch") == pytest.approx(_hash_vector("query itch"))
    with pytest.raises(vectors.EmbedError) as err:
        vectors.Embedder(cfg, tmp_path, offline=True).query("x")
    assert "not downloaded yet" in str(err.value) and "DESIGNER_EMBED_MODEL_PATH" in str(err.value)
    with pytest.raises(vectors.EmbedError, match="no config.json"):
        vectors.Embedder(vectors.EmbedConfig(cfg.model, path=str(tmp_path)), None, offline=True).query("x")


def test_the_database_remembers_backend_and_path():
    import duckdb

    con = duckdb.connect()
    con.execute("CREATE SCHEMA graph; CREATE TABLE graph.meta (key VARCHAR, value VARCHAR)")
    con.execute("""INSERT INTO graph.meta VALUES ('embed_model', 'Qwen/Qwen3-Embedding-0.6B'), ('embed_dim', '1024'),
                   ('embed_base_url', ''), ('embed_model_dir', '/m'), ('embed_backend', 'sentence-transformers'),
                   ('embed_model_path', '/Users/me/models/qwen3')""")
    vectors._EMBEDDERS.clear()
    e = vectors.query_embedder(con)
    assert (e.cfg.engine, e.cfg.path, e.offline) == ("sentence-transformers", "/Users/me/models/qwen3", True)
    vectors._EMBEDDERS.clear()


def _safetensors(n_floats: int) -> bytes:
    import json
    import struct

    header = json.dumps({"w": {"dtype": "F32", "shape": [n_floats], "data_offsets": [0, 4 * n_floats]}}).encode()
    return struct.pack("<Q", len(header)) + header + b"\x00" * (4 * n_floats)


def test_a_hub_that_lists_no_sizes_still_downloads_checked_files(tmp_path, monkeypatch):
    """What an organisation's hub did: siblings with no size and no
    checksum (sorting them by size crashed)."""
    import json

    files = {**REPO, "model.safetensors": _safetensors(50)}
    info = {"siblings": [{"rfilename": p} for p in files]}  # no sha, no sizes
    routes = {"/revision/main?blobs=true": json.dumps(info).encode(),
              **{f"/resolve/main/{p}": b for p, b in files.items()}}
    seen: list[str] = []
    _fake_get(monkeypatch, routes, seen)  # no file tree on this hub either
    folder = vectors.download_repo("Qwen/Qwen3-Embedding-0.6B", tmp_path)
    assert (folder / "model.safetensors").read_bytes() == files["model.safetensors"]
    assert vectors.repo_complete(folder)
    assert any("/tree/main" in u for u in seen)
    seen.clear()
    vectors.download_repo("Qwen/Qwen3-Embedding-0.6B", tmp_path)
    assert not any("/resolve/" in u for u in seen)  # whole, valid files are kept

    # cut short: caught by the safetensors header, then by JSON parsing
    routes["/resolve/main/model.safetensors"] = files["model.safetensors"][:-10]
    (folder / "model.safetensors").unlink()
    with pytest.raises(vectors.EmbedError, match="its header says"):
        vectors.download_repo("Qwen/Qwen3-Embedding-0.6B", tmp_path)
    routes["/resolve/main/model.safetensors"] = files["model.safetensors"]
    routes["/resolve/main/config.json"] = b'{"model_type": "qw'
    (folder / "config.json").unlink()
    with pytest.raises(vectors.EmbedError, match="not valid JSON"):
        vectors.download_repo("Qwen/Qwen3-Embedding-0.6B", tmp_path)


def test_sizes_missing_from_the_description_come_from_the_file_tree(tmp_path, monkeypatch):
    import json

    info = {"sha": "c0ffee", "siblings": [{"rfilename": p} for p in REPO]}
    tree = [{"type": "file", "path": p, "size": len(b),
             **({"lfs": {"oid": hashlib.sha256(b"other").hexdigest()}} if p.endswith(".safetensors") else {})}
            for p, b in REPO.items()]
    routes = {"/revision/main?blobs=true": json.dumps(info).encode(),
              "/tree/c0ffee?recursive=true": json.dumps(tree).encode(),
              **{f"/resolve/c0ffee/{p}": b for p, b in REPO.items()}}
    _fake_get(monkeypatch, routes, [])
    with pytest.raises(vectors.EmbedError, match="SHA-256 differs"):  # the tree's checksum is used
        vectors.download_repo("Qwen/Qwen3-Embedding-0.6B", tmp_path)
