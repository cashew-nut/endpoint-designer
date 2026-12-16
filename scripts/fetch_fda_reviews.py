#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["truststore>=0.10", "certifi>=2024.2.2"]
# ///
"""Download the FDA approval letters and review packages listed in
fda_review_urls.tsv into cache/fda/, for the build to read offline.

Run this on a laptop. www.accessdata.fda.gov refuses cloud containers (it
redirects them to an "abuse detection" page), so these documents cannot be
fetched from the project's cloud environment.

    uv run scripts/fetch_fda_reviews.py               # fetch everything not already cached
    uv run scripts/fetch_fda_reviews.py --dry-run     # list what would be fetched
    uv run scripts/fetch_fda_reviews.py --only copd   # one indication

uv reads the dependency block at the top of this file and installs them in a
throwaway environment; nothing else needs installing. TLS is verified against
the operating system's certificate store (truststore), which is what fixes
"unable to get local issuer certificate" on a Mac, including behind a
TLS-inspecting proxy that re-signs traffic; certifi's bundle is the fallback. A review row whose URL is a table-of-contents page
(...TOC.html) is expanded: the page is saved and every PDF it links to is
fetched (medical, statistical, clinical pharmacology, summary reviews...).
Files already in the cache are skipped, so a run can be interrupted and
repeated. Every file fetched is recorded in cache/fda/manifest.json with its
URL, SHA-256 and fetch time.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import ssl
import sys
import time
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urljoin, urlparse
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parent
DEFAULT_LIST = HERE / "fda_review_urls.tsv"
DEFAULT_OUT = HERE.parent / "cache" / "fda"
DEFAULT_UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) endpoint-designer/0.1"


def tls_context() -> ssl.SSLContext:
    """The OS trust store if truststore is installed, else certifi's bundle,
    else Python's default. python.org builds of Python on macOS ship with no
    CA certificates of their own, which is the usual cause of
    CERTIFICATE_VERIFY_FAILED / "unable to get local issuer certificate"."""
    try:
        import truststore

        return truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    except ImportError:
        pass
    try:
        import certifi

        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


TLS = tls_context()


class BlockedError(RuntimeError):
    """FDA served its bot-detection page instead of the document."""


class _PdfLinks(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.hrefs: list[str] = []

    def handle_starttag(self, tag, attrs):
        if tag.lower() == "a":
            href = dict(attrs).get("href") or ""
            if href.lower().split("?")[0].endswith(".pdf"):
                self.hrefs.append(href)


def pdf_links(html: str, base_url: str) -> list[str]:
    parser = _PdfLinks()
    parser.feed(html)
    seen, out = set(), []
    for href in parser.hrefs:
        url = urljoin(base_url, href).replace("http://", "https://", 1)
        if url not in seen:
            seen.add(url)
            out.append(url)
    return out


def fetch(url: str, user_agent: str, timeout: float = 120) -> bytes:
    req = Request(url, headers={"User-Agent": user_agent, "Accept": "*/*"})
    with urlopen(req, timeout=timeout, context=TLS) as resp:
        final = resp.geturl()
        body = resp.read()
        ctype = resp.headers.get("Content-Type", "")
    if "apology" in final or b"abuse-detection" in body[:4000]:
        raise BlockedError(f"FDA served its bot-detection page for {url}")
    if url.lower().endswith(".pdf") and not body.startswith(b"%PDF"):
        raise RuntimeError(f"expected a PDF from {url}, got {ctype or 'unknown content'}")
    return body


def local_path(out_dir: Path, application: str, url: str) -> Path:
    name = Path(urlparse(url).path).name
    return out_dir / application / re.sub(r"[^A-Za-z0-9._-]", "_", name)


def load_manifest(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def save(out_dir, manifest, row, url, body, kind):
    dest = local_path(out_dir, row["application"], url)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(body)
    manifest[str(dest.relative_to(out_dir))] = {
        "url": url,
        "kind": kind,
        "indication": row["indication"],
        "brand": row["brand"],
        "application": row["application"],
        "submission": row["submission"],
        "action_date": row["date"],
        "doc_type": row["doc_type"],
        "sha256": hashlib.sha256(body).hexdigest(),
        "bytes": len(body),
        "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    return dest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", type=Path, default=DEFAULT_LIST)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--only", help="restrict to one indication (atopic_dermatitis, copd)")
    ap.add_argument("--delay", type=float, default=3.0, help="seconds between requests")
    ap.add_argument("--user-agent", default=DEFAULT_UA)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    with args.list.open(newline="") as fh:
        rows = [r for r in csv.DictReader(fh, delimiter="\t") if not args.only or r["indication"] == args.only]

    args.out.mkdir(parents=True, exist_ok=True)
    manifest_path = args.out / "manifest.json"
    manifest = load_manifest(manifest_path)
    fetched = skipped = failed = 0

    def get(url: str) -> bytes | None:
        nonlocal failed
        time.sleep(args.delay)
        try:
            return fetch(url, args.user_agent)
        except BlockedError:
            raise
        except (HTTPError, URLError, RuntimeError, TimeoutError, ssl.SSLError) as exc:
            print(f"  ! {url}: {exc}", file=sys.stderr)
            failed += 1
            return None

    try:
        for row in rows:
            url = row["url"]
            print(f"{row['brand']} {row['submission']} {row['doc_type']}: {url}")
            is_toc = url.lower().endswith((".html", ".htm", ".cfm"))
            targets = [url]
            if is_toc:
                toc_dest = local_path(args.out, row["application"], url)
                if toc_dest.exists():
                    html = toc_dest.read_text(errors="replace")
                elif args.dry_run:
                    print("  (table of contents; its PDFs are listed when it is fetched)")
                    continue
                else:
                    body = get(url)
                    if body is None:
                        continue
                    save(args.out, manifest, row, url, body, "toc")
                    html = body.decode("utf-8", errors="replace")
                    fetched += 1
                targets = pdf_links(html, url)
                print(f"  table of contents lists {len(targets)} PDF(s)")
            for target in targets:
                dest = local_path(args.out, row["application"], target)
                if dest.exists():
                    skipped += 1
                    continue
                if args.dry_run:
                    print(f"  would fetch {target}")
                    continue
                body = get(target)
                if body is None:
                    continue
                save(args.out, manifest, row, target, body, "document")
                fetched += 1
                print(f"  saved {dest.relative_to(args.out)} ({len(body) // 1024} KB)")
                manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True))
    except BlockedError as exc:
        print(f"\nStopped: {exc}.\nThis machine is being refused too. Try again later, from another "
              "network, or open the URL in a browser and save the PDF into the folder above.",
              file=sys.stderr)
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True))
        return 2

    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True))
    print(f"\nfetched {fetched}, already cached {skipped}, failed {failed} -> {args.out}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
