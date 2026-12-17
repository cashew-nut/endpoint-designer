"""Page text of a PDF, the fast way (pdfium), for every parser that reads
prose: regulator reports, SmPC sections 4.1 and 5.1, the full-text chunks."""
from __future__ import annotations

from collections.abc import Iterator


def page_texts(pdf_bytes: bytes) -> Iterator[str]:
    """Each page's text, in order. Stop early and the document is closed."""
    import pypdfium2 as pdfium

    doc = pdfium.PdfDocument(pdf_bytes)
    try:
        for i in range(len(doc)):
            yield doc[i].get_textpage().get_text_range()
    finally:
        doc.close()
