import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).parents[1] / "scripts" / "fetch_fda_reviews.py"
spec = importlib.util.spec_from_file_location("fetch_fda_reviews", SCRIPT)
ffr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ffr)


def test_pdf_links_resolve_relative_and_absolute():
    html = ('<a href="761055Orig1s000MedR.pdf">m</a>'
            '<A HREF="/drugsatfda_docs/nda/2017/761055Orig1s000StatR.pdf">s</A><a href="x.html">x</a>')
    base = "https://www.accessdata.fda.gov/drugsatfda_docs/nda/2017/761055Orig1s000TOC.html"
    assert ffr.pdf_links(html, base) == [
        "https://www.accessdata.fda.gov/drugsatfda_docs/nda/2017/761055Orig1s000MedR.pdf",
        "https://www.accessdata.fda.gov/drugsatfda_docs/nda/2017/761055Orig1s000StatR.pdf",
    ]


def test_import_files_fda_pdfs_by_application_number(tmp_path):
    src = tmp_path / "Downloads"
    src.mkdir()
    (src / "761055Orig1s064.pdf").write_bytes(b"%PDF-1.4 review")
    (src / "holiday.pdf").write_bytes(b"%PDF-1.4 not ours")
    rows = [{"indication": "copd", "brand": "DUPIXENT", "application": "BLA761055", "submission": "SUPPL64",
             "date": "20240927", "doc_type": "Review", "url": "https://example/761055Orig1s064.pdf", "note": ""}]
    out = tmp_path / "cache"
    manifest: dict = {}
    assert ffr.import_dir(rows, src, out, manifest) == 1
    assert (out / "BLA761055" / "761055Orig1s064.pdf").exists()
    assert not (out / "BLA761055" / "holiday.pdf").exists()
    assert manifest["BLA761055/761055Orig1s064.pdf"]["via"] == "browser"


def test_url_list_has_every_row():
    import csv

    with SCRIPT.with_name("fda_review_urls.tsv").open() as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    assert len(rows) == 23
    assert all(r["url"].startswith("https://www.accessdata.fda.gov/") for r in rows)
