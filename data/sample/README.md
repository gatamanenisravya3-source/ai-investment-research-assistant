# Sample data

These documents are **entirely synthetic**, written for this demo repo. They describe two
fictional companies — Solara Dynamics Inc. (ticker: SLRA) and Northbridge Robotics Corp.
(ticker: NBRC) — across the three document types this project targets: an SEC 10-K
filing, an earnings call transcript, and a quarterly shareholder letter (financial
report). No real company, filing, or transcript was copied or referenced.

Each company's documents are numerically consistent with each other (e.g. a guidance
range stated in one quarter's shareholder letter matches the "prior guidance" referenced
in the next quarter's earnings call), so multi-document questions have a real, traceable
answer to find.

They exist so the ingestion → retrieval → multi-agent → eval pipeline has concrete,
citable, comparable text to reason over without needing a live SEC EDGAR fetch or any
proprietary data. Swap this folder for real filings/transcripts at any time — nothing
elsewhere in the code assumes these specific companies.
