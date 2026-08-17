"""Derives real, non-fabricated document metadata from the sample corpus's filename
convention (company / document_type / fiscal_year / quarter) and from lightweight content
scanning for section headers. Nothing here is invented — it's parsed directly from the
actual filenames and text this repo ships with. Swap in a different corpus and update the
COMPANY_SLUGS/SECTION_MARKERS below rather than hand-tagging metadata.
"""

from __future__ import annotations

import re

COMPANY_SLUGS = {
    "solara_dynamics": "Solara Dynamics",
    "northbridge_robotics": "Northbridge Robotics",
}

_YEAR_RE = re.compile(r"20\d{2}")
_QUARTER_RE = re.compile(r"q([1-4])", re.IGNORECASE)

SECTION_MARKERS = [
    "ITEM 1A.",
    "ITEM 1.",
    "ITEM 7A.",
    "ITEM 7.",
    "CAPITAL ALLOCATION",
    "OUTLOOK",
    "ANALYST Q&A",
    "LIQUIDITY AND CAPITAL RESOURCES",
]


def parse_filename_metadata(filename: str) -> dict:
    """{company, document_type, fiscal_year, quarter} derived purely from the filename's
    naming convention. Unknown fields are omitted rather than guessed."""
    stem = filename.lower().removesuffix(".txt")
    metadata: dict = {}

    for slug, company in COMPANY_SLUGS.items():
        if stem.startswith(slug):
            metadata["company"] = company
            break

    if "10k" in stem:
        metadata["document_type"] = "10-K"
    elif "earnings_call" in stem:
        metadata["document_type"] = "Earnings Call Transcript"
    elif "shareholder_letter" in stem:
        metadata["document_type"] = "Shareholder Letter"

    year_match = _YEAR_RE.search(stem)
    if year_match:
        metadata["fiscal_year"] = int(year_match.group(0))

    quarter_match = _QUARTER_RE.search(stem)
    if quarter_match:
        metadata["quarter"] = f"Q{quarter_match.group(1)}"

    return metadata


def detect_section(chunk_text: str) -> str | None:
    """Best-effort section label from the start of a chunk, based on the actual section
    headers used in the sample documents. Returns None rather than guessing."""
    head = chunk_text[:200].upper()
    for marker in SECTION_MARKERS:
        if marker in head:
            return marker.title()
    return None
