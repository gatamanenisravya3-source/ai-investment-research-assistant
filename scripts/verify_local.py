"""Check the running local demo through HTTP and save actual responses.

Run from the repository root: python scripts/verify_local.py
This ingests the bundled synthetic documents into the local demo database.
"""

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.eval.dataset import GOLD_QA  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:58000")
    parser.add_argument("--output", default="validation/local-smoke.json")
    args = parser.parse_args()

    def request(path, payload=None, method=None):
        body = json.dumps(payload).encode() if payload is not None else None
        req = Request(
            args.base_url + path,
            data=body,
            headers={"Content-Type": "application/json"},
            method=method,
        )
        with urlopen(req, timeout=120) as response:
            return json.load(response)

    report = {"timestamp_utc": datetime.now(UTC).isoformat(), "base_url": args.base_url}
    report["health"] = request("/health")
    report["ready"] = request("/ready")
    assert report["health"]["status"] == "alive"
    assert report["ready"]["status"] == "ready"
    assert report["ready"]["llm_mode"] == "mock", "This check is for the mock demo only"
    assert not report["ready"]["pinecone_configured"], "Use the local-only configuration"
    report["ingest"] = request("/ingest", method="POST")
    report["repeat_ingest"] = request("/ingest", method="POST")
    assert report["ingest"]["documents"] == 6
    assert report["repeat_ingest"]["chunks_embedded"] == 0
    assert report["repeat_ingest"]["duplicates_skipped"] == report["ingest"]["chunks"]
    report["research"] = []
    for case in GOLD_QA:
        response = request("/research", {"question": case["question"]})
        assert response["answer"] and response["citations"]
        assert response["trace"]["llm_mode"] == "mock"
        sources = [item["source"] for item in response["citations"]]
        report["research"].append({
            "question": case["question"],
            "expected_source": case["expected_source"],
            "source_hit": case["expected_source"] in sources,
            "response": response,
        })
    try:
        request("/research", {"question": "   "})
        raise AssertionError("Blank question was accepted")
    except HTTPError as exc:
        assert exc.code == 400
        report["blank_question_status"] = exc.code
    no_evidence = request("/research", {"question": "Solara Dynamics revenue in 2099?"})
    assert not no_evidence["citations"] and not no_evidence["grounded"]
    report["no_evidence"] = no_evidence
    report["source_hits"] = sum(item["source_hit"] for item in report["research"])
    report["question_count"] = len(GOLD_QA)
    report["limitation"] = "Synthetic corpus and mock model; not an LLM quality benchmark."
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"HTTP checks passed; expected source found for {report['source_hits']}/"
          f"{len(GOLD_QA)} questions. Evidence: {output}")


if __name__ == "__main__":
    main()
