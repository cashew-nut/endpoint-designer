"""One HTTP session for every fetcher: OS trust store, polite pacing, retries.

TLS is verified against the operating system's certificate store via
truststore, which is what makes this work on a Mac with python.org Python
(no bundled CA certificates) and behind a corporate proxy that re-signs HTTPS.
"""
from __future__ import annotations

import time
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
    def __init__(self, retries: int = 5, timeout: float = 60):
        self.session = requests.Session()
        self.session.headers["User-Agent"] = USER_AGENT
        self.retries = retries
        self.timeout = timeout
        self._last: dict[str, float] = {}

    def _pace(self, host: str) -> None:
        wait = MIN_INTERVAL.get(host, 0.2) - (time.monotonic() - self._last.get(host, 0.0))
        if wait > 0:
            time.sleep(wait)
        self._last[host] = time.monotonic()

    def get(self, url: str, params: dict | None = None) -> requests.Response:
        host = urlparse(url).netloc
        last_exc: Exception | None = None
        for attempt in range(self.retries):
            self._pace(host)
            try:
                resp = self.session.get(url, params=params, timeout=self.timeout)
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
