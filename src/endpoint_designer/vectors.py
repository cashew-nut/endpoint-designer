"""Embeddings for every passage, for search by meaning.

The build embeds each passage once and stores the vectors beside the graph,
in `graph.embedding` (one FLOAT[n] array per passage). A query is embedded
with the same model and compared by cosine similarity in DuckDB itself
(`array_cosine_similarity`), over every passage: a few tens of thousands of
vectors take milliseconds, so there is no index and no extension to download.

The model is set like the build's language models, in the environment or a
`.env` file:

  DESIGNER_EMBED_MODEL      default BAAI/bge-small-en-v1.5, run locally (see
                            below); `none` turns semantic search off
  DESIGNER_EMBED_BASE_URL   an OpenAI-compatible /embeddings endpoint instead:
                            your gateway, Ollama (http://localhost:11434/v1),
                            LM Studio, OpenAI
  DESIGNER_EMBED_API_KEY    its key, when it needs one
  DESIGNER_EMBED_QUERY_PREFIX, DESIGNER_EMBED_DOCUMENT_PREFIX
                            text put before a query or a passage, for models
                            trained with one (nomic-embed-text wants
                            "search_query: " and "search_document: ")

With no base URL the model runs on this machine with fastembed (ONNX Runtime,
CPU, no PyTorch). Its files (about 65 MB for bge-small) are downloaded from
Hugging Face once, into `cache/models/`, on the first build that is not
--offline; after that everything works offline.

Vectors are cached in `cache/embeddings.duckdb` by model and passage text, so
a rebuild embeds only new or changed passages.
"""
from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path

import duckdb
import requests

from . import http as _http  # noqa: F401  (OS trust store for requests and the model download)
from .llm import _dotenv

DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"
OFF = ("none", "off", "")
BATCH = 64


class EmbedError(RuntimeError):
    pass


@dataclass(frozen=True)
class EmbedConfig:
    model: str
    base_url: str = ""
    api_key: str = ""
    query_prefix: str = ""
    document_prefix: str = ""

    @property
    def off(self) -> bool:
        return self.model.lower() in OFF

    @property
    def local(self) -> bool:
        return not self.base_url

    def describe(self) -> str:
        if self.off:
            return "off (keyword search only)"
        return f"{self.model} ({'local, fastembed' if self.local else self.base_url})"


def config() -> EmbedConfig:
    env = {**_dotenv(), **os.environ}
    return EmbedConfig(
        model=env.get("DESIGNER_EMBED_MODEL", DEFAULT_MODEL).strip(),
        base_url=env.get("DESIGNER_EMBED_BASE_URL", "").strip().rstrip("/"),
        api_key=env.get("DESIGNER_EMBED_API_KEY", "").strip(),
        query_prefix=env.get("DESIGNER_EMBED_QUERY_PREFIX", ""),
        document_prefix=env.get("DESIGNER_EMBED_DOCUMENT_PREFIX", ""),
    )


class Embedder:
    """Embeds passages and queries with one configured model."""

    def __init__(self, cfg: EmbedConfig, model_dir: Path | None = None, *, offline: bool = False):
        self.cfg = cfg
        self.model_dir = Path(model_dir) if model_dir else None
        self.offline = offline
        self._local = None

    def _fastembed(self):
        """The local model: from cache/models/ when it is there, else
        downloaded into it (unless offline)."""
        if self._local is None:
            try:
                from fastembed import TextEmbedding
            except ImportError as exc:  # pragma: no cover - a dependency
                raise EmbedError(f"fastembed is not installed: {exc}") from exc
            try:  # fastembed logs a missing local copy as an ERROR before we download it
                from loguru import logger

                logger.disable("fastembed")
            except ImportError:  # pragma: no cover
                pass
            cache_dir = str(self.model_dir) if self.model_dir else None
            try:
                self._local = TextEmbedding(self.cfg.model, cache_dir=cache_dir, local_files_only=True)
            except Exception as exc:  # noqa: BLE001 - not downloaded yet, or not a fastembed model
                if self.offline:
                    raise EmbedError(f"{self.cfg.model} is not in {cache_dir} yet "
                                     "(run `designer build` once without --offline)") from exc
                try:
                    self._local = TextEmbedding(self.cfg.model, cache_dir=cache_dir)
                except Exception as exc2:  # noqa: BLE001 - a download or model error, reported as one
                    raise EmbedError(f"could not load {self.cfg.model}: {exc2}") from exc2
        return self._local

    def documents(self, texts: list[str]) -> list[list[float]]:
        texts = [self.cfg.document_prefix + t for t in texts]
        if self.cfg.local:
            return [v.tolist() for v in self._fastembed().passage_embed(texts, batch_size=BATCH)]
        return self._remote(texts)

    def query(self, text: str) -> list[float]:
        if self.cfg.local:
            return next(iter(self._fastembed().query_embed([self.cfg.query_prefix + text]))).tolist()
        return self._remote([self.cfg.query_prefix + text])[0]

    def _remote(self, texts: list[str]) -> list[list[float]]:
        headers = {"Content-Type": "application/json"}
        if self.cfg.api_key:
            headers["Authorization"] = f"Bearer {self.cfg.api_key}"
        out: list[list[float]] = []
        for i in range(0, len(texts), BATCH):
            try:
                r = requests.post(f"{self.cfg.base_url}/embeddings", headers=headers, timeout=120,
                                  json={"model": self.cfg.model, "input": texts[i:i + BATCH]})
                r.raise_for_status()
                data = sorted(r.json()["data"], key=lambda d: d.get("index", 0))
            except (requests.RequestException, KeyError, ValueError) as exc:
                raise EmbedError(f"{self.cfg.base_url}/embeddings: {exc}") from exc
            out.extend(d["embedding"] for d in data)
        return out


def _key(model: str, text: str) -> str:
    return hashlib.sha1(f"{model}\x1f{text}".encode()).hexdigest()


def _embed_text(title: str | None, text: str) -> str:
    """What the model reads for a passage: the document's title (which names
    the product and the kind of document) and the passage."""
    return f"{title}\n{text}" if title else text


def embed_passages(con: duckdb.DuckDBPyConnection, cache, *, log=lambda _m: None, offline: bool = False,
                   cfg: EmbedConfig | None = None) -> int:
    """Embed the passages of the database being built into graph.embedding:
    every one with words to read, not the single numbers (a label or SmPC
    table cell, a registry results value), which keyword search and the
    structured tools serve better.
    Returns the number of passages embedded; 0, with a log line saying why,
    when semantic search is off or the model can't be had."""
    cfg = cfg or config()
    if cfg.off:
        log("semantic search: off (DESIGNER_EMBED_MODEL=none); keyword search only")
        return 0
    root = Path(cache.root)
    embedder = Embedder(cfg, root / "models", offline=offline)
    rows = con.execute("""
        SELECT ps.passage_id, d.title, ps.text FROM graph.passage ps JOIN graph.document d USING (doc_id)
        WHERE length(ps.text) >= 20 AND NOT (ps.kind = 'table_cell' OR
              (ps.kind = 'structured' AND starts_with(ps.locator, 'resultsSection')))
        ORDER BY ps.passage_id""").fetchall()
    texts = {pid: _embed_text(title, text) for pid, title, text in rows}
    keys = [_key(cfg.model, t) for t in texts.values()]
    store_path = root / "embeddings.duckdb"
    root.mkdir(parents=True, exist_ok=True)
    store = duckdb.connect(str(store_path))
    try:
        store.execute("CREATE TABLE IF NOT EXISTS vec (model VARCHAR, key VARCHAR, vec FLOAT[], PRIMARY KEY (model, key))")
        store.execute("CREATE TEMP TABLE want (passage_id VARCHAR, key VARCHAR)")
        store.execute("INSERT INTO want SELECT unnest(?), unnest(?)", [list(texts), keys])
        missing = [pid for (pid,) in store.execute("""
            SELECT w.passage_id FROM want w LEFT JOIN vec v ON v.model = ? AND v.key = w.key
            WHERE v.key IS NULL ORDER BY w.passage_id""", [cfg.model]).fetchall()]
        if missing:
            log(f"semantic search: embedding {len(missing)} passages with {cfg.describe()} "
                f"({len(texts) - len(missing)} cached)")
            try:
                for i in range(0, len(missing), 2048):
                    batch = missing[i:i + 2048]
                    vecs = embedder.documents([texts[p] for p in batch])
                    store.execute("INSERT OR REPLACE INTO vec SELECT ?, unnest(?), unnest(?)",
                                  [cfg.model, [_key(cfg.model, texts[p]) for p in batch], vecs])
                    if len(missing) > 2048:
                        log(f"  {min(i + 2048, len(missing))}/{len(missing)}")
            except EmbedError as exc:
                log(f"semantic search: off for this build, {exc}; keyword search still works")
                return 0
        dim = store.execute("SELECT len(vec) FROM vec WHERE model = ? LIMIT 1", [cfg.model]).fetchone()
    finally:
        store.close()
    if not dim:
        return 0
    dim = int(dim[0])
    con.execute(f"ATTACH '{store_path.resolve()}' AS embed_store (READ_ONLY)")
    try:
        con.execute("CREATE TEMP TABLE embed_want (passage_id VARCHAR, key VARCHAR)")
        con.execute("INSERT INTO embed_want SELECT unnest(?), unnest(?)", [list(texts), keys])
        con.execute(f"CREATE TABLE graph.embedding (passage_id VARCHAR PRIMARY KEY, vec FLOAT[{dim}])")
        con.execute(f"""INSERT INTO graph.embedding
                        SELECT w.passage_id, v.vec::FLOAT[{dim}] FROM embed_want w
                        JOIN embed_store.vec v ON v.model = ? AND v.key = w.key""", [cfg.model])
        con.execute("DROP TABLE embed_want")
    finally:
        con.execute("DETACH embed_store")
    con.execute("INSERT INTO graph.meta VALUES ('embed_model', ?), ('embed_dim', ?), ('embed_base_url', ?), "
                "('embed_model_dir', ?)", [cfg.model, str(dim), cfg.base_url, str((root / 'models').resolve())])
    n = con.execute("SELECT count(*) FROM graph.embedding").fetchone()[0]
    log(f"semantic search: {n} passages embedded with {cfg.describe()}")
    return n


# ── query time ────────────────────────────────────────────────────────────

_EMBEDDERS: dict[tuple, Embedder] = {}


def query_embedder(con) -> Embedder | None:
    """The embedder for the model this database was built with, kept loaded
    between calls (the MCP server asks many questions). None when the database
    has no embeddings."""
    meta = dict(con.execute("SELECT key, value FROM graph.meta WHERE starts_with(key, 'embed_')").fetchall())
    if not meta.get("embed_model"):
        return None
    cfg = config()
    # The database's model decides; the environment only supplies a key and prefixes.
    cfg = EmbedConfig(meta["embed_model"], meta.get("embed_base_url") or "",
                      cfg.api_key if cfg.base_url == (meta.get("embed_base_url") or "") else "",
                      cfg.query_prefix, cfg.document_prefix)
    k = (cfg, meta.get("embed_model_dir"))
    if k not in _EMBEDDERS:
        _EMBEDDERS[k] = Embedder(cfg, Path(meta["embed_model_dir"]) if meta.get("embed_model_dir") else None,
                                 offline=True)
    return _EMBEDDERS[k]


def nearest(con, vector: list[float], k: int = 200) -> list[tuple[str, float]]:
    """The k passages closest to `vector`, by cosine similarity, best first."""
    dim = len(vector)
    return con.execute(f"""
        SELECT passage_id, array_cosine_similarity(vec, ?::FLOAT[{dim}]) AS sim
        FROM graph.embedding ORDER BY sim DESC LIMIT ?""", [vector, k]).fetchall()


def has_embeddings(con) -> bool:
    return bool(con.execute("""SELECT count(*) FROM information_schema.tables
                               WHERE table_schema = 'graph' AND table_name = 'embedding'""").fetchone()[0])


