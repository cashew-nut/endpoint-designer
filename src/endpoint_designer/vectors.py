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
import re
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

import duckdb
import requests

from . import http as _http  # noqa: F401  (OS trust store for requests and the model download)
from .llm import _dotenv

DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"
OFF = ("none", "off", "")
BATCH = 64
# ONNX Runtime on the CPU everywhere: the same numbers on every machine, and no
# second (CoreML) copy of the model to download on a Mac.
CPU = ["CPUExecutionProvider"]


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

    def __init__(self, cfg: EmbedConfig, model_dir: Path | None = None, *, offline: bool = False,
                 log=lambda _m: None):
        self.cfg = cfg
        self.log = log
        self.model_dir = Path(model_dir) if model_dir else None
        self.offline = offline
        self._local = None

    def _fastembed(self):
        """The local model, from its folder in cache/models/; downloaded into
        it first (unless offline) when it is not there."""
        if self._local is None:
            try:
                from fastembed import TextEmbedding
            except ImportError as exc:  # pragma: no cover - a dependency
                raise EmbedError(f"fastembed is not installed: {exc}") from exc
            try:  # fastembed logs its own download attempts as errors; ours say what failed
                from loguru import logger

                logger.disable("fastembed")
            except ImportError:  # pragma: no cover
                pass
            root = self.model_dir or Path("cache/models")
            folder = model_folder(self.cfg.model, root)
            if not is_complete(self.cfg.model, folder):
                try:  # a copy fastembed downloaded itself (builds before this folder existed)
                    self._local = TextEmbedding(self.cfg.model, cache_dir=str(root), local_files_only=True,
                                                providers=CPU)
                    return self._local
                except Exception:  # noqa: BLE001 - not there
                    pass
                if self.offline:
                    raise EmbedError(f"{self.cfg.model} is not downloaded yet: run `uv run designer models --check` "
                                     f"(or a build without --offline) once while online{MANUAL_HINT}")
                self.log(f"semantic search: downloading {self.cfg.model} (once) into {model_folder(self.cfg.model, root)}")
                download_model(self.cfg.model, root)
            try:
                self._local = TextEmbedding(self.cfg.model, specific_model_path=str(folder), providers=CPU)
            except Exception as exc:  # noqa: BLE001 - a broken or partial file
                bad = [why for name in model_files(self.cfg.model)[1]
                       if (why := check_file(self.cfg.model, name, (folder / name).read_bytes()
                                             if (folder / name).is_file() else b""))]
                raise EmbedError(f"could not load {self.cfg.model} from {folder}: "
                                 f"{'; '.join(bad) if bad else exc}{MANUAL_HINT}") from exc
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


# ── the local model's files ───────────────────────────────────────────────

# What fastembed reads besides the ONNX file. All but tokenizer.json are small.
TOKENIZER_FILES = ("config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json")
MANUAL_HINT = (". Or download its files in a browser: `uv run designer models --embed-urls` lists them, then "
               "`uv run designer models --embed-import ~/Downloads`")


# The default model's files, pinned to one revision: a download is kept only
# if its size and SHA-256 match, so a proxy's "blocked" page or a sign-in page
# saved under the model's name is caught at once, with what came back.
PINNED = {
    "BAAI/bge-small-en-v1.5": ("aa8f8b060edb00e03bfdd08813a2949946c8ba55", {
        "model_optimized.onnx": (66465124, "51f1bd0addd6e859e42c2c8021a5e5461385bb676a649f4b269aa445449f2431"),
        "config.json": (706, "13582bcf2effc85b7bf3d3f5532e686bc1c9ce86bb009d10f0ec33cbe92299dd"),
        "tokenizer.json": (711396, "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66"),
        "tokenizer_config.json": (1242, "0b29c7bfc889e53b36d9dd3e686dd4300f6525110eaa98c76a5dafceb2029f53"),
        "special_tokens_map.json": (695, "5d5b662e421ea9fac075174bb0688ee0d9431699900b90662acd44b2a350503a"),
    }),
}


def model_files(model: str) -> tuple[str, list[str]]:
    """(Hugging Face repository, file names) of a fastembed model."""
    from fastembed import TextEmbedding

    desc = next((d for d in TextEmbedding._list_supported_models() if d.model.lower() == model.lower()), None)
    if desc is None or not desc.sources.hf:
        raise EmbedError(f"{model} is not a model fastembed can run here; name one from "
                         "`fastembed.TextEmbedding.list_supported_models()`, or set DESIGNER_EMBED_BASE_URL to "
                         "embed with a server")
    return desc.sources.hf, list(dict.fromkeys([desc.model_file, *desc.additional_files, *TOKENIZER_FILES]))


def model_folder(model: str, root: Path) -> Path:
    return Path(root) / model.replace("/", "__")


def is_complete(model: str, folder: Path) -> bool:
    try:
        _, files = model_files(model)
    except EmbedError:
        return False
    want = PINNED.get(model, (None, {}))[1]
    return all((folder / f).is_file() and (folder / f).stat().st_size == want.get(f, ((folder / f).stat().st_size,))[0]
               and (folder / f).stat().st_size > 0 for f in files)


def _is_page(body: bytes, name: str) -> bool:
    head = body[:2000].lstrip().lower()
    return (head.startswith((b"<!doctype", b"<html", b"<?xml")) or b"<html" in head
            or (not name.endswith(".json") and head.startswith(b"{")))


def check_file(model: str, name: str, body: bytes, source: str = "") -> str | None:
    """Why `body` is not the model's file `name`, or None when it is. A
    pinned model's file must match its size and SHA-256; any other must at
    least be something other than a web page."""
    want = PINNED.get(model, (None, {}))[1].get(name)
    if want and (len(body), hashlib.sha256(body).hexdigest()) == want:
        return None
    if not want and body and not _is_page(body, name):
        return None
    got = f"{len(body):,} bytes" + (f" from {source}" if source else "") + (f", expected {want[0]:,}" if want else "")
    if _is_page(body, name):
        text = body[:3000].decode("utf-8", "replace")
        text = re.sub(r"(?is)<(script|style)[^>]*>.*?</\1>", " ", text)
        snippet = " ".join(re.sub(r"<[^>]+>", " ", text).split())[:200]
        return f"{name}: got {got}: a web page, not the file (a proxy's block or sign-in page?): “{snippet}”"
    return f"{name}: got {got}, not the published file (cut short or changed on the way)"


def _hf_env() -> dict[str, str]:
    """HF_ENDPOINT (an organisation's own Hugging Face hub or a mirror) and
    HF_TOKEN (an access token for it), from the environment or .env."""
    env = {**_dotenv(), **os.environ}
    return {k: env[k].strip() for k in ("HF_ENDPOINT", "HF_TOKEN") if env.get(k, "").strip()}


def model_urls(model: str) -> list[tuple[str, str]]:
    """(file, URL) for each of the model's files. HF_ENDPOINT names a mirror."""
    repo, files = model_files(model)
    base = (_hf_env().get("HF_ENDPOINT") or "https://huggingface.co").rstrip("/")
    rev = PINNED.get(model, ("main", {}))[0]
    return [(f, f"{base}/{repo}/resolve/{rev}/{f}") for f in files]


def download_model(model: str, root: Path, log=lambda _m: None) -> Path:
    """Download the model's files into cache/models/<model>/ with the same
    HTTP stack as `designer fetch` (the OS certificate store), then with the
    system curl if Python can't connect or gets something that is not the
    file. Raises EmbedError naming what each got, and the browser route."""
    from .http import Http, curl_get

    folder = model_folder(model, root)
    folder.mkdir(parents=True, exist_ok=True)
    http = Http(retries=2, timeout=300)
    token = _hf_env().get("HF_TOKEN")
    if token:  # requests drops it when a redirect leaves the hub's host
        http.session.headers["Authorization"] = f"Bearer {token}"
    hosts: set[str] = set()
    for name, url in model_urls(model):
        dest = folder / name
        if dest.is_file() and check_file(model, name, dest.read_bytes()) is None:
            continue
        log(f"downloading {url}")
        body = None
        reasons = []
        try:
            resp = http.get(url)
            hosts.add(urlparse(resp.url).netloc)
            why = check_file(model, name, resp.content, f"{urlparse(resp.url).netloc} ({resp.headers.get('Content-Type', '?')})")
            if why is None:
                body = resp.content
            else:
                reasons.append(f"Python: {why}")
        except Exception as exc:  # noqa: BLE001 - reported with the curl attempt's
            reasons.append(f"Python: {_reason(exc)}")
        if body is None:
            info: dict = {}
            try:
                got = curl_get(url, info=info, bearer=token)
                hosts.add(urlparse(info.get("url", url)).netloc)
                why = check_file(model, name, got, f"{urlparse(info.get('url', url)).netloc} "
                                                   f"({info.get('content_type') or '?'})")
                if why is None:
                    body = got
                else:
                    reasons.append(f"curl: {why}")
            except Exception as exc:  # noqa: BLE001
                reasons.append(f"curl: {_reason(exc)}")
        if body is None:
            asked = urlparse(url).netloc
            moved = sorted(h for h in hosts if h and h != asked and not h.endswith(("hf.co", "huggingface.co")))
            hint = ""
            if moved:
                hint = (f". Your network sends {asked} to {moved[0]}: if that is your organisation's own Hugging "
                        f"Face hub, put HF_ENDPOINT=https://{moved[0]} and HF_TOKEN=<an access token from it> in "
                        ".env and try again")
            raise EmbedError(f"could not download {model} ({name} from {url}): {'; '.join(reasons)}{hint}"
                             f"{MANUAL_HINT}")
        tmp = dest.with_suffix(dest.suffix + ".part")
        tmp.write_bytes(body)
        tmp.replace(dest)
    return folder


def import_model(model: str, root: Path, source: Path) -> tuple[Path, list[str]]:
    """Copy the model's files from a folder (e.g. ~/Downloads, after a
    browser download) into cache/models/<model>/. A file is found by its name,
    by a browser's renaming of it ("config (1).json", "config.json.txt"), or,
    for a pinned model, by its size and checksum whatever it is called.
    Returns the folder and, for each file still missing, why."""
    import shutil

    source = Path(source).expanduser()
    folder = model_folder(model, root)
    folder.mkdir(parents=True, exist_ok=True)
    pinned = PINNED.get(model, (None, {}))[1]
    candidates = [p for p in source.iterdir() if p.is_file()] if source.is_dir() else []
    missing = []
    for name, _url in model_urls(model):
        stem, dot, ext = name.rpartition(".")
        renamed = re.compile(rf"^{re.escape(stem)}(?: ?\(\d+\)|-\d+)?\.{re.escape(ext)}(?:\.txt)?$", re.I)
        found = [p for p in candidates if renamed.match(p.name)]
        if name in pinned:
            size = pinned[name][0]
            found += [p for p in candidates if p.stat().st_size == size and p not in found]
        reasons = []
        for src in sorted(found, key=lambda p: (p.name != name, -p.stat().st_mtime)):
            why = check_file(model, name, src.read_bytes(), str(src))
            if why is None:
                shutil.copyfile(src, folder / name)
                break
            reasons.append(why)
        else:
            if (folder / name).is_file() and check_file(model, name, (folder / name).read_bytes()) is None:
                continue
            missing.append(reasons[0] if reasons else name)
    return folder, missing


def _reason(exc: Exception) -> str:
    """The cause of a failed download, as plainly as it can be said."""
    text = str(exc)
    if "CERTIFICATE_VERIFY_FAILED" in text or "certificate" in text.lower():
        return f"the TLS certificate was not trusted ({text[:200]})"
    m = re.search(r"\b(40[13]|407)\b", text)
    if m:
        return f"refused with HTTP {m.group(1)}, perhaps a proxy or firewall blocks huggingface.co ({text[:200]})"
    return text[:300]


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
    embedder = Embedder(cfg, root / "models", offline=offline, log=log)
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


