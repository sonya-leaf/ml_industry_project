import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import qa  # noqa: E402
from guardrails import sanitize_question  # noqa: E402
from qa.retrieve import index_records  # noqa: E402
from utils import load_records, repo_path, require_valid  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="Interactive QA over incident records")
    ap.add_argument("--system", choices=["baseline", "v1", "v2"], default="v2")
    ap.add_argument("--records", default=repo_path("data", "golden_set", "parsed_docs", "qa"))
    args = ap.parse_args()

    try:
        records = [require_valid(record, "incident_record") for record in load_records(args.records)]
        if not records:
            ap.error(f"No IncidentRecord JSON files in {args.records}")
        index, records_by_id = index_records(records)
    except (OSError, ValueError) as exc:
        ap.error(str(exc))

    eof = "Ctrl-Z then Enter" if os.name == "nt" else "Ctrl-D"
    print(f"system={args.system} records={len(records)}  ({eof} to quit)")

    while True:
        try:
            question = input("question> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not question:
            continue
        clean, removed = sanitize_question(question)
        for snippet in removed:
            print(f"[guardrail removed: {snippet}]")
        try:
            resp = qa.answer(args.system, clean, index, records_by_id)
        except (RuntimeError, ValueError, OSError) as exc:
            print(f"  QA failed: {exc}", file=sys.stderr)
            continue
        print(f"  status: {resp.get('status')}")
        print(f"  answer: {resp.get('answer')}")
        for c in resp.get("citations", []):
            print(f"  cite:   {c.get('incident_id')}")
        print()


if __name__ == "__main__":
    main()
