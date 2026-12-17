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
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

import duckdb

from . import http as _http  # noqa: F401  (OS trust store for requests and the model download)
from . import llm
from .llm import _dotenv

DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"
OFF = ("none", "off", "")
BATCH = 64
ST_BATCH = 16
ST_MAX_TOKENS = 512  # passages are at most ~300 words; longer windows only cost time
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
    backend: str = "auto"  # auto | fastembed | sentence-transformers
    path: str = ""         # a folder that already holds the model (DESIGNER_EMBED_MODEL_PATH)
    concurrency: int = 4   # requests in flight to an endpoint (DESIGNER_EMBED_CONCURRENCY)

    @property
    def off(self) -> bool:
        return self.model.lower() in OFF

    @property
    def local(self) -> bool:
        return not self.base_url

    @property
    def engine(self) -> str:
        """fastembed (ONNX, the default model) or sentence-transformers (the
        model's own published weights, e.g. Qwen/Qwen3-Embedding-0.6B or
        google/embeddinggemma-2, run with PyTorch)."""
        if self.backend in ("fastembed", "sentence-transformers"):
            return self.backend
        return "fastembed" if self.model == DEFAULT_MODEL and not self.path else "sentence-transformers"

    def describe(self) -> str:
        if self.off:
            return "off (keyword search only)"
        return f"{self.model} ({f'local, {self.engine}' if self.local else self.base_url})"


def config() -> EmbedConfig:
    env = {**_dotenv(), **os.environ}
    return EmbedConfig(
        model=env.get("DESIGNER_EMBED_MODEL", DEFAULT_MODEL).strip(),
        base_url=env.get("DESIGNER_EMBED_BASE_URL", "").strip().rstrip("/"),
        api_key=env.get("DESIGNER_EMBED_API_KEY", "").strip(),
        query_prefix=env.get("DESIGNER_EMBED_QUERY_PREFIX", ""),
        document_prefix=env.get("DESIGNER_EMBED_DOCUMENT_PREFIX", ""),
        backend=(env.get("DESIGNER_EMBED_BACKEND") or "auto").strip().lower(),
        path=str(Path(env["DESIGNER_EMBED_MODEL_PATH"].strip()).expanduser()) if env.get(
            "DESIGNER_EMBED_MODEL_PATH", "").strip() else "",
        concurrency=_concurrency(env.get("DESIGNER_EMBED_CONCURRENCY", ""), env.get("DESIGNER_EMBED_BASE_URL", "")),
    )


def _concurrency(value: str, base_url: str) -> int:
    """Requests in flight to an embedding endpoint: as set, else 1 for a
    server on this machine (it would only queue them) and 4 for any other."""
    if value.strip():
        try:
            return max(1, int(value))
        except ValueError as exc:
            raise EmbedError(f"DESIGNER_EMBED_CONCURRENCY must be a whole number, not {value!r}") from exc
    host = urlparse(base_url if "//" in base_url else f"//{base_url}").hostname or ""
    return 1 if host in llm.LOCAL_HOSTS else 4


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

    def _st(self):
        """A sentence-transformers model, from DESIGNER_EMBED_MODEL_PATH or
        its folder in cache/models/; its published files downloaded there
        first (unless offline). Its own prompts (a query instruction for
        Qwen3, task prompts for EmbeddingGemma) are applied by encode_query
        and encode_document."""
        if self._local is None:
            root = self.model_dir or Path("cache/models")
            folder = Path(self.cfg.path) if self.cfg.path else model_folder(self.cfg.model, root)
            if not self.cfg.path and not repo_complete(folder):
                if self.offline:
                    raise EmbedError(f"{self.cfg.model} is not downloaded yet: run `uv run designer models --check` "
                                     "once while online, or set DESIGNER_EMBED_MODEL_PATH to a folder that holds it")
                self.log(f"semantic search: downloading {self.cfg.model} (once) into {folder}")
                download_repo(self.cfg.model, root, log=self.log)
            if not (folder / "config.json").is_file():
                raise EmbedError(f"{folder} does not hold a model (no config.json)")
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise EmbedError(f"{self.cfg.model} needs sentence-transformers, which is not installed here "
                                 f"({exc}); it is installed on macOS and Linux by `uv run`") from exc
            try:
                import torch
                from transformers.utils import logging as hf_logging

                hf_logging.set_verbosity_error()
                hf_logging.disable_progress_bar()
                # float32: bfloat16 weights run far slower on most CPUs, and
                # Apple's GPU (which sentence-transformers picks on a Mac) is happy with it.
                model = SentenceTransformer(str(folder), local_files_only=True,
                                            model_kwargs={"dtype": torch.float32})
            except Exception as exc:  # noqa: BLE001 - reported as one
                raise EmbedError(f"could not load {self.cfg.model} from {folder}: {exc}") from exc
            model.max_seq_length = min(model.max_seq_length or ST_MAX_TOKENS, ST_MAX_TOKENS)
            self._local = model
        return self._local

    def documents(self, texts: list[str]) -> list[list[float]]:
        texts = [self.cfg.document_prefix + t for t in texts]
        if self.cfg.local and self.cfg.engine == "sentence-transformers":
            m = self._st()
            enc = getattr(m, "encode_document", None) or m.encode
            return enc(texts, batch_size=ST_BATCH, normalize_embeddings=True, show_progress_bar=False).tolist()
        if self.cfg.local:
            return [v.tolist() for v in self._fastembed().passage_embed(texts, batch_size=BATCH)]
        return self._remote(texts)

    def query(self, text: str) -> list[float]:
        if self.cfg.local and self.cfg.engine == "sentence-transformers":
            m = self._st()
            enc = getattr(m, "encode_query", None) or m.encode
            return enc([self.cfg.query_prefix + text], normalize_embeddings=True)[0].tolist()
        if self.cfg.local:
            return next(iter(self._fastembed().query_embed([self.cfg.query_prefix + text]))).tolist()
        return self._remote([self.cfg.query_prefix + text])[0]

    def _remote(self, texts: list[str]) -> list[list[float]]:
        """An OpenAI-compatible /embeddings endpoint, BATCH texts a request,
        `concurrency` requests at once, rate limits waited out (llm._post)."""
        headers = {}
        if self.cfg.api_key:
            headers["Authorization"] = f"Bearer {self.cfg.api_key}"
        url = f"{self.cfg.base_url}/embeddings"

        def batch(start: int) -> list[list[float]]:
            try:
                reply = llm._post(llm._session(), url, {"model": self.cfg.model, "input": texts[start:start + BATCH]},
                                  120, headers)
                return [d["embedding"] for d in sorted(reply["data"], key=lambda d: d.get("index", 0))]
            except (llm.LLMError, KeyError, TypeError) as exc:
                raise EmbedError(f"{url}: {exc}") from exc

        starts = list(range(0, len(texts), BATCH))
        with ThreadPoolExecutor(max_workers=max(1, min(self.cfg.concurrency, len(starts)))) as pool:
            return [v for vecs in pool.map(batch, starts) for v in vecs]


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


class _Fetcher:
    """Gets one file at a time: Python with the OS certificate store, then
    the system curl; `check` says why a body is not the file. Remembers the
    hosts answers came from, to name a redirect to another hub."""

    def __init__(self):
        from .http import Http

        self.http = Http(retries=2, timeout=600)
        self.token = _hf_env().get("HF_TOKEN")
        if self.token:  # requests drops it when a redirect leaves the hub's host
            self.http.headers["Authorization"] = f"Bearer {self.token}"
        self.hosts: set[str] = set()

    def get(self, url: str, what: str, check) -> bytes:
        from .http import curl_get

        reasons = []
        try:
            resp = self.http.get(url)
            self.hosts.add(urlparse(resp.url).netloc)
            why = check(resp.content, f"{urlparse(resp.url).netloc} ({resp.headers.get('Content-Type', '?')})")
            if why is None:
                return resp.content
            reasons.append(f"Python: {why}")
        except Exception as exc:  # noqa: BLE001 - reported with the curl attempt's
            reasons.append(f"Python: {_reason(exc)}")
        info: dict = {}
        try:
            got = curl_get(url, info=info, bearer=self.token)
            self.hosts.add(urlparse(info.get("url", url)).netloc)
            why = check(got, f"{urlparse(info.get('url', url)).netloc} ({info.get('content_type') or '?'})")
            if why is None:
                return got
            reasons.append(f"curl: {why}")
        except Exception as exc:  # noqa: BLE001
            reasons.append(f"curl: {_reason(exc)}")
        asked = urlparse(url).netloc
        moved = sorted(h for h in self.hosts if h and h != asked and not h.endswith(("hf.co", "huggingface.co")))
        hint = ""
        if moved:
            hint = (f". Your network sends {asked} to {moved[0]}: if that is your organisation's own Hugging "
                    f"Face hub, put HF_ENDPOINT=https://{moved[0]} and HF_TOKEN=<an access token from it> in "
                    ".env and try again")
        raise EmbedError(f"could not download {what} from {url}: {'; '.join(reasons)}{hint}")


def _save(dest: Path, body: bytes) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    tmp.write_bytes(body)
    tmp.replace(dest)


def download_model(model: str, root: Path, log=lambda _m: None) -> Path:
    """Download a fastembed model's files into cache/models/<model>/ (see
    _Fetcher). Raises EmbedError naming what each try got, and the browser
    route."""
    folder = model_folder(model, root)
    folder.mkdir(parents=True, exist_ok=True)
    fetch = _Fetcher()
    for name, url in model_urls(model):
        dest = folder / name
        if dest.is_file() and check_file(model, name, dest.read_bytes()) is None:
            continue
        log(f"downloading {url}")
        try:
            body = fetch.get(url, f"{model} ({name})", lambda b, src, n=name: check_file(model, n, b, src))
        except EmbedError as exc:
            raise EmbedError(f"{exc}{MANUAL_HINT}") from None
        _save(dest, body)
    return folder


# Files of a published model repository that running it does not need.
_SKIP = re.compile(r"(^|/)(README\.md|\.gitattributes|.*\.ipynb|.*\.(png|jpg|gif|pdf))$|"
                   r"^(onnx|openvino|coreml|gguf)/|\.(gguf|h5|msgpack|ot)$|^(tf_|flax_|pytorch_model).*", re.I)
COMPLETE = ".complete.json"


def repo_complete(folder: Path) -> bool:
    import json

    marker = folder / COMPLETE
    if not marker.is_file():
        return False
    try:
        files = json.loads(marker.read_text())["files"]
    except (ValueError, KeyError):
        return False
    return all((folder / f).is_file() and (folder / f).stat().st_size == size for f, size in files.items())


def _sizes_from_tree(fetch, base: str, model: str, commit: str, files: dict, log) -> None:
    """Fill in sizes and SHA-256s that a hub's model description left out
    from its file tree, where it has one. Best effort: a hub without it
    leaves them unknown."""
    import json

    url = f"{base}/api/models/{model}/tree/{commit}?recursive=true"

    def is_tree(body: bytes, src: str) -> str | None:
        try:
            return None if isinstance(json.loads(body), list) else "not a file tree"
        except ValueError:
            return "not a file tree"

    try:
        tree = json.loads(fetch.get(url, f"the file tree of {model}", is_tree))
    except EmbedError:
        return
    for t in tree:
        f = files.get(t.get("path") or "")
        if f is not None and t.get("type") == "file":
            f["size"] = f["size"] if f["size"] is not None else t.get("size")
            f["sha"] = f["sha"] or (t.get("lfs") or {}).get("oid")


def _format_problem(path: str, body: bytes) -> str | None:
    """Why a downloaded file is not what its name says, when the hub gave no
    size or checksum to compare with: JSON must parse, safetensors must hold
    exactly the tensors its header lists, and nothing may be a web page."""
    import json
    import struct

    if not body:
        return f"{path}: empty"
    if _is_page(body, path + ".json"):
        return f"{path}: a web page, not the file"
    if path.endswith(".json"):
        try:
            json.loads(body)
        except ValueError:
            return f"{path}: not valid JSON (cut short?)"
    if path.endswith(".safetensors"):
        try:
            (n,) = struct.unpack("<Q", body[:8])
            header = json.loads(body[8:8 + n])
            end = max((t["data_offsets"][1] for k, t in header.items() if k != "__metadata__"), default=0)
        except (struct.error, ValueError, KeyError, TypeError, IndexError):
            return f"{path}: not a safetensors file"
        if len(body) != 8 + n + end:
            return f"{path}: {len(body):,} bytes, its header says {8 + n + end:,} (cut short?)"
    return None


def download_repo(model: str, root: Path, log=lambda _m: None, revision: str = "main") -> Path:
    """Download a model's own published repository (e.g. the original
    Qwen/Qwen3-Embedding-0.6B, as approved, not a conversion of it) into
    cache/models/<model>/, every file it needs to run, each checked against
    the size and SHA-256 the hub lists for it. From HF_ENDPOINT (with
    HF_TOKEN) when set."""
    import json

    env = _hf_env()
    base = (env.get("HF_ENDPOINT") or "https://huggingface.co").rstrip("/")
    fetch = _Fetcher()
    # The call huggingface_hub itself makes, so a mirror that serves the
    # official client serves this too; blobs=true adds sizes and SHA-256s.
    info_url = f"{base}/api/models/{model}/revision/{revision}?blobs=true"

    def is_info(body: bytes, src: str) -> str | None:
        try:
            data = json.loads(body)
        except ValueError:
            return check_file(model, "listing", body, src) or f"not a model description ({len(body):,} bytes from {src})"
        if isinstance(data, dict) and isinstance(data.get("siblings"), list):
            return None
        return (f"the hub answered {str(data)[:200]} (a gated or private model needs HF_TOKEN; "
                "check the model's name on that hub)")

    log(f"asking {info_url}")
    try:
        info = json.loads(fetch.get(info_url, f"the file list of {model}", is_info))
    except EmbedError as exc:
        raise EmbedError(f"{exc}. Or put the model's folder on this machine yourself and set "
                         "DESIGNER_EMBED_MODEL_PATH to it") from None
    commit = info.get("sha") or revision
    files = {}
    for f in info["siblings"]:
        path = f.get("rfilename") or ""
        if path and not _SKIP.search(path):
            files[path] = {"size": f.get("size"), "sha": (f.get("lfs") or {}).get("sha256")}
    if any(p.endswith(".safetensors") for p in files):
        files = {p: f for p, f in files.items() if not p.endswith(".bin")}
    if "config.json" not in files:
        raise EmbedError(f"{model} on {base} has no config.json: is it a sentence-transformers or transformers model?")
    if any(f["size"] is None for f in files.values()):
        _sizes_from_tree(fetch, base, model, commit, files, log)
    if any(f["size"] is None for f in files.values()):
        log(f"{base} lists no size or checksum for some files: checking each one's format instead")
    folder = model_folder(model, root)
    for path, f in sorted(files.items(), key=lambda kv: kv[1]["size"] or 0):
        dest = folder / path
        size, sha = f["size"], f["sha"]
        if dest.is_file() and (dest.stat().st_size == size if size is not None
                               else _format_problem(path, dest.read_bytes()) is None):
            continue

        def ok(body: bytes, src: str, path=path, size=size, sha=sha) -> str | None:
            html = _is_page(body, path + ".json")  # an HTML page, whatever the file's own type
            if (size is not None and len(body) != size) or (size is None and html):
                if html:
                    return check_file(model, path, body, src)
                return f"{path}: got {len(body):,} bytes from {src}, expected {size:,} (cut short?)"
            if sha and len(sha) == 64 and hashlib.sha256(body).hexdigest() != sha:
                return f"{path}: SHA-256 differs from the hub's listing (changed on the way)"
            if size is None and (why := _format_problem(path, body)):
                return f"{why} ({len(body):,} bytes from {src})"
            return None

        url = f"{base}/{model}/resolve/{commit}/{path}"
        log(f"downloading {path} ({(size or 0) / 1e6:,.0f} MB)" if (size or 0) > 5e6 else f"downloading {path}")
        _save(dest, fetch.get(url, f"{model} ({path})", ok))
    (folder / COMPLETE).write_text(json.dumps({"model": model, "endpoint": base, "commit": commit,
                                               "files": {p: (folder / p).stat().st_size for p in files}}, indent=1))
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
            # Saved a slice at a time, so a stopped build carries on where it was.
            step = 256 if cfg.local and cfg.engine == "sentence-transformers" else 2048
            started = time.monotonic()
            try:
                for i in range(0, len(missing), step):
                    batch = missing[i:i + step]
                    vecs = embedder.documents([texts[p] for p in batch])
                    store.execute("INSERT OR REPLACE INTO vec SELECT ?, unnest(?), unnest(?)",
                                  [cfg.model, [_key(cfg.model, texts[p]) for p in batch], vecs])
                    done = min(i + step, len(missing))
                    if len(missing) > step:
                        rate = done / max(time.monotonic() - started, 1e-6)
                        left = (len(missing) - done) / rate
                        log(f"  {done}/{len(missing)} ({rate:.1f}/s"
                            + (f", about {left / 60:.0f} min to go)" if done < len(missing) else ")"))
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
                "('embed_model_dir', ?), ('embed_backend', ?), ('embed_model_path', ?)",
                [cfg.model, str(dim), cfg.base_url, str((root / 'models').resolve()), cfg.engine, cfg.path])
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
                      cfg.query_prefix, cfg.document_prefix,
                      backend=meta.get("embed_backend") or "auto", path=meta.get("embed_model_path") or "")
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


