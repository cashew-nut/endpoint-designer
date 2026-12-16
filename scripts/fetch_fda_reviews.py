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
    uv run scripts/fetch_fda_reviews.py --via curl    # download with the system's curl instead of Python
    uv run scripts/fetch_fda_reviews.py --urls        # print every URL, to open in a browser instead
    uv run scripts/fetch_fda_reviews.py --import ~/Downloads   # file PDFs saved from a browser

How it connects. Python first, verifying TLS against the OS certificate store
(truststore), with certifi's bundle as fallback. If that still fails with a
certificate error, the run switches to the system `curl` for the rest of the
files: on a Mac, curl uses the same certificate handling as Safari and Chrome,
so whatever opens in your browser downloads this way too. Nothing needs
installing or configuring beyond uv.

A review row whose URL is a table-of-contents page (...TOC.html) is expanded:
the page is saved and every PDF it links to is fetched (medical, statistical,
clinical pharmacology, summary reviews...). Files already in the cache are
skipped, so a run can be interrupted and repeated. Every file is recorded in
cache/fda/manifest.json with its URL, SHA-256 and fetch time.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import shutil
import ssl
import subprocess
import sys
import tempfile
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


def tls_context() -> tuple[ssl.SSLContext, str]:
    """The OS trust store if truststore is installed, else certifi's bundle,
    else Python's default; and a description of which one, for the log."""
    try:
        import truststore

        return truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT), "the operating system's certificate store (truststore)"
    except ImportError:
        pass
    try:
        import certifi

        return ssl.create_default_context(cafile=certifi.where()), f"certifi's bundle ({certifi.where()})"
    except ImportError:
        return ssl.create_default_context(), "Python's default certificates (run with `uv run` to use the OS store)"


TLS, TLS_SOURCE = tls_context()


class BlockedError(RuntimeError):
    """FDA served its bot-detection page instead of the document."""


class CertificateError(RuntimeError):
    """TLS verification failed for a host."""


def _is_cert_error(exc: BaseException) -> bool:
    reason = getattr(exc, "reason", exc)
    return isinstance(reason, ssl.SSLError) or "CERTIFICATE_VERIFY_FAILED" in str(exc) or "issuer certificate" in str(exc)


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


def _check(url: str, final_url: str, body: bytes) -> bytes:
    if "apology" in final_url or b"abuse-detection" in body[:4000]:
        raise BlockedError(f"FDA served its bot-detection page for {url}")
    if url.lower().endswith(".pdf") and not body.startswith(b"%PDF"):
        raise RuntimeError(f"expected a PDF from {url}, got something else ({body[:60]!r})")
    return body


def fetch_python(url: str, user_agent: str, timeout: float = 120) -> bytes:
    req = Request(url, headers={"User-Agent": user_agent, "Accept": "*/*"})
    try:
        with urlopen(req, timeout=timeout, context=TLS) as resp:
            return _check(url, resp.geturl(), resp.read())
    except (URLError, ssl.SSLError) as exc:
        if _is_cert_error(exc):
            raise CertificateError(f"{urlparse(url).netloc}: {getattr(exc, 'reason', exc)}") from exc
        raise


def fetch_curl(url: str, user_agent: str, timeout: float = 120) -> bytes:
    curl = shutil.which("curl")
    if not curl:
        raise RuntimeError("curl is not on PATH")
    with tempfile.NamedTemporaryFile(delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        proc = subprocess.run(
            [curl, "--silent", "--show-error", "--location", "--fail", "--retry", "2",
             "--max-time", str(int(timeout)), "--user-agent", user_agent,
             "--output", str(tmp_path), "--write-out", "%{url_effective}", url],
            capture_output=True, text=True,
        )
        if proc.returncode != 0:
            msg = proc.stderr.strip() or f"curl exited {proc.returncode}"
            if proc.returncode in (35, 51, 58, 60, 77, 83):
                raise CertificateError(f"{urlparse(url).netloc} (curl): {msg}")
            raise RuntimeError(msg)
        return _check(url, proc.stdout.strip(), tmp_path.read_bytes())
    finally:
        tmp_path.unlink(missing_ok=True)


def local_path(out_dir: Path, application: str, url: str) -> Path:
    name = Path(urlparse(url).path).name
    return out_dir / application / re.sub(r"[^A-Za-z0-9._-]", "_", name)


def load_manifest(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def record(out_dir, manifest, row, url, dest: Path, body: bytes, kind: str, via: str) -> None:
    manifest[str(dest.relative_to(out_dir))] = {
        "url": url,
        "kind": kind,
        "via": via,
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


def save(out_dir, manifest, row, url, body, kind, via) -> Path:
    dest = local_path(out_dir, row["application"], url)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(body)
    record(out_dir, manifest, row, url, dest, body, kind, via)
    return dest


def print_urls(rows: list[dict]) -> None:
    print("Open each URL in your browser and save the PDF.")
    print("A 'contents page' lists several PDFs: save every PDF it links to.")
    print("Then run:  uv run scripts/fetch_fda_reviews.py --import ~/Downloads\n")
    for r in rows:
        kind = "contents page" if r["url"].lower().endswith((".html", ".htm", ".cfm")) else "PDF"
        print(f"{r['brand']:<10} {r['submission']:<8} {r['doc_type']:<15} {kind:<13} {r['url']}")


def import_dir(rows: list[dict], src: Path, out_dir: Path, manifest: dict) -> int:
    """Copy PDFs saved from a browser into cache/fda/<application>/, matching
    each file to an application by the number FDA puts at the start of every
    file name (761055Orig1s000MedR.pdf -> BLA761055)."""
    apps = {re.sub(r"\D", "", r["application"]): r for r in rows}
    n = 0
    for pdf in sorted(src.expanduser().glob("*.pdf")):
        m = re.match(r"(\d{6})", pdf.name)
        row = apps.get(m.group(1)) if m else None
        if row is None:
            continue
        body = pdf.read_bytes()
        if not body.startswith(b"%PDF"):
            print(f"  skipped {pdf.name}: not a PDF")
            continue
        dest = out_dir / row["application"] / re.sub(r"[^A-Za-z0-9._-]", "_", pdf.name)
        if dest.exists():
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(body)
        record(out_dir, manifest, row, f"manual:{pdf.name}", dest, body, "document", "browser")
        print(f"  imported {pdf.name} -> {dest.relative_to(out_dir)}")
        n += 1
    return n


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", type=Path, default=DEFAULT_LIST)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--only", help="restrict to one indication (atopic_dermatitis, copd)")
    ap.add_argument("--delay", type=float, default=3.0, help="seconds between requests")
    ap.add_argument("--user-agent", default=DEFAULT_UA)
    ap.add_argument("--via", choices=("auto", "python", "curl"), default="auto",
                    help="auto: Python, switching to curl on a certificate error (default)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--urls", action="store_true", help="print every URL for downloading in a browser, and exit")
    ap.add_argument("--import", dest="import_from", type=Path, metavar="DIR",
                    help="file PDFs saved from a browser (e.g. ~/Downloads) into the cache, and exit")
    args = ap.parse_args(argv)

    with args.list.open(newline="") as fh:
        rows = [r for r in csv.DictReader(fh, delimiter="\t") if not args.only or r["indication"] == args.only]

    if args.urls:
        print_urls(rows)
        return 0

    args.out.mkdir(parents=True, exist_ok=True)
    manifest_path = args.out / "manifest.json"
    manifest = load_manifest(manifest_path)

    def flush():
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True))

    if args.import_from:
        n = import_dir(rows, args.import_from, args.out, manifest)
        flush()
        print(f"\nimported {n} PDF(s) into {args.out}")
        return 0

    via = args.via
    print(f"TLS: {'system curl' if via == 'curl' else 'Python, verifying with ' + TLS_SOURCE}")
    fetched = skipped = failed = 0

    def get(url: str) -> tuple[bytes | None, str]:
        nonlocal failed, via
        time.sleep(args.delay)
        try:
            if via == "curl":
                return fetch_curl(url, args.user_agent), "curl"
            try:
                return fetch_python(url, args.user_agent), "python"
            except CertificateError as exc:
                if via == "python" or not shutil.which("curl"):
                    raise
                print(f"  Python could not verify the certificate for {exc}\n"
                      "  switching to the system curl for the rest of this run")
                via = "curl"
                return fetch_curl(url, args.user_agent), "curl"
        except (BlockedError, CertificateError):
            raise
        except (HTTPError, URLError, RuntimeError, TimeoutError, ssl.SSLError) as exc:
            print(f"  ! {url}: {exc}", file=sys.stderr)
            failed += 1
            return None, via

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
                    print("  (contents page; its PDFs are listed once it is fetched)")
                    continue
                else:
                    body, how = get(url)
                    if body is None:
                        continue
                    save(args.out, manifest, row, url, body, "toc", how)
                    html = body.decode("utf-8", errors="replace")
                    fetched += 1
                targets = pdf_links(html, url)
                print(f"  contents page lists {len(targets)} PDF(s)")
            for target in targets:
                dest = local_path(args.out, row["application"], target)
                if dest.exists():
                    skipped += 1
                    continue
                if args.dry_run:
                    print(f"  would fetch {target}")
                    continue
                body, how = get(target)
                if body is None:
                    continue
                dest = save(args.out, manifest, row, target, body, "document", how)
                fetched += 1
                print(f"  saved {dest.relative_to(args.out)} ({len(body) // 1024} KB, via {how})")
                flush()
    except CertificateError as exc:
        flush()
        print(
            f"\nStopped: the certificate for {exc} could not be verified, by Python or by curl.\n"
            "Something between this machine and FDA presents a certificate this machine doesn't trust.\n"
            "No-admin way round it: download in a browser instead.\n"
            "  uv run scripts/fetch_fda_reviews.py --urls                 # the list to open\n"
            "  uv run scripts/fetch_fda_reviews.py --import ~/Downloads   # file what you saved",
            file=sys.stderr,
        )
        return 3
    except BlockedError as exc:
        flush()
        print(f"\nStopped: {exc}.\nFDA is refusing this network for now. Try again later or from another "
              "network, or use --urls and a browser.", file=sys.stderr)
        return 2

    flush()
    print(f"\nfetched {fetched}, already cached {skipped}, failed {failed} -> {args.out}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
