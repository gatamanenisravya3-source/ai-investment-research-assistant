"""Save real local-model answers for manual review on the six synthetic gold questions."""

import argparse
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from urllib.request import Request, urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.eval.dataset import GOLD_QA  # noqa: E402

BASE = "http://127.0.0.1:58000"
OUTPUT = Path("validation/ollama-evaluation.json")


def request(path, payload=None, method=None):
    req = Request(BASE + path, method=method,
                  data=json.dumps(payload).encode() if payload is not None else None,
                  headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=900) as response:
        return json.load(response)


def main():
    global BASE, OUTPUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default=BASE)
    parser.add_argument("--output", default=str(OUTPUT))
    args = parser.parse_args()
    BASE, OUTPUT = args.base_url.rstrip("/"), Path(args.output)
    ready = request("/ready")
    assert ready["llm_mode"] == "local" and ready["status"] == "ready"
    report = {
        "timestamp_utc": datetime.now(UTC).isoformat(), "ready": ready,
        "limitation": "Six synthetic questions; source hits and self-critique are not "
                      "independent answer-quality scores. Review saved answers against references.",
        "ingest": request("/ingest", method="POST"), "cases": [],
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    for case in GOLD_QA:
        start = time.perf_counter()
        response = request("/research", {"question": case["question"]})
        record = {**case, "elapsed_seconds": round(time.perf_counter() - start, 2),
                  "response": response,
                  "source_hit": any(c["source"] == case["expected_source"]
                                    for c in response["citations"])}
        report["cases"].append(record)
        OUTPUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Question {len(report['cases'])}/6: {record['elapsed_seconds']}s, "
              f"source_hit={record['source_hit']}", flush=True)
    report["no_evidence"] = request("/research", {"question": "Solara Dynamics revenue in 2099?"})
    OUTPUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()
