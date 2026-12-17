"""One HTTP session for every fetcher: OS trust store, polite pacing, retries.

TLS is verified against the operating system's certificate store via
truststore, which is what makes this work on a Mac with python.org Python
(no bundled CA certificates) and behind a corporate proxy that re-signs HTTPS.
"""
from __future__ import annotations

import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from urllib.parse import urlparse

import requests
import truststore

truststore.inject_into_ssl()

USER_AGENT = "endpoint-designer/0.1 (public-data research build)"

# Seconds between requests to the same host. E-utilities allows 3/s without a
# key; openFDA 240/min; EMA rate-limits its document server.
MIN_INTERVAL = {
    "eutils.ncbi.nlm.nih.gov": 0.4,
    "www.ema.europa.eu": 2.0,
    "api.fda.gov": 0.3,
    "clinicaltrials.gov": 0.2,
}


class FetchError(RuntimeError):
    pass


class Http:
    """Safe to share between threads: each host gets its own lock and
    session, so requests to one host go one at a time, `MIN_INTERVAL` apart
    (a 429's wait included), while different hosts are fetched at once."""

    def __init__(self, retries: int = 5, timeout: float = 60):
        self.retries = retries
        self.timeout = timeout
        self.headers = {"User-Agent": USER_AGENT}
        self._hosts: dict[str, tuple[threading.Lock, requests.Session]] = {}
        self._hosts_lock = threading.Lock()
        self._last: dict[str, float] = {}

    def _host(self, host: str) -> tuple[threading.Lock, requests.Session]:
        with self._hosts_lock:
            if host not in self._hosts:
                session = requests.Session()
                session.headers.update(self.headers)
                self._hosts[host] = (threading.Lock(), session)
            return self._hosts[host]

    def _pace(self, host: str) -> None:
        wait = MIN_INTERVAL.get(host, 0.2) - (time.monotonic() - self._last.get(host, 0.0))
        if wait > 0:
            time.sleep(wait)
        self._last[host] = time.monotonic()

    def get(self, url: str, params: dict | None = None) -> requests.Response:
        host = urlparse(url).netloc
        lock, session = self._host(host)
        with lock:
            return self._get(session, host, url, params)

    def _get(self, session: requests.Session, host: str, url: str, params: dict | None) -> requests.Response:
        last_exc: Exception | None = None
        for attempt in range(self.retries):
            self._pace(host)
            try:
                resp = session.get(url, params=params, timeout=self.timeout)
            except requests.RequestException as exc:
                last_exc = exc
            else:
                if resp.status_code == 429:
                    # Rate limited (EMA's document server does this after a
                    # few PDFs): wait as told, else half a minute and longer.
                    last_exc = FetchError(f"429 from {resp.url}")
                    after = resp.headers.get("Retry-After", "")
                    time.sleep(float(after) if after.isdigit() else 30 * (attempt + 1))
                    continue
                if resp.status_code >= 500:
                    last_exc = FetchError(f"{resp.status_code} from {resp.url}")
                elif resp.status_code >= 400:
                    raise FetchError(f"{resp.status_code} from {resp.url}: {resp.text[:200]}")
                else:
                    return resp
            time.sleep(2 ** attempt * 2)
        raise FetchError(f"giving up on {url}: {last_exc}")


def curl_get(url: str, timeout: float = 600, info: dict | None = None, bearer: str | None = None) -> bytes:
    """GET with the system curl: on a Mac it trusts what Safari trusts,
    which helps where Python's TLS stack is refused (a corporate proxy).
    `info`, when given, receives the final URL and content type."""
    curl = shutil.which("curl")
    if not curl:
        raise FetchError("curl is not on PATH")
    with tempfile.NamedTemporaryFile(delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        proc = subprocess.run(
            [curl, "--silent", "--show-error", "--location", "--fail", "--retry", "2",
             "--max-time", str(int(timeout)), "--user-agent", USER_AGENT, "--output", str(tmp_path),
             "--write-out", "%{url_effective}\n%{content_type}",
             # curl sends a custom Authorization header to the first host only, not after a redirect
             *(["--header", f"Authorization: Bearer {bearer}"] if bearer else []), url],
            capture_output=True, text=True)
        if proc.returncode != 0:
            raise FetchError(proc.stderr.strip() or f"curl exited {proc.returncode}")
        if info is not None:
            final, _, ctype = proc.stdout.partition("\n")
            info.update(url=final.strip(), content_type=ctype.strip())
        return tmp_path.read_bytes()
    finally:
        tmp_path.unlink(missing_ok=True)
