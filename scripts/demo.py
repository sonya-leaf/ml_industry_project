import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import qa  # noqa: E402
from guardrails import sanitize_question  # noqa: E402
from qa.retrieve import index_records  # noqa: E402
from scripts.run import SYSTEMS, parse_document  # noqa: E402
from utils import repo_path  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="End-to-end demo on golden-set samples")
    ap.add_argument("--parse-system", choices=SYSTEMS, default="v2")
    ap.add_argument("--system", choices=SYSTEMS, default="v2")
    ap.add_argument("--doc", default=None, help="one raw .docx/.doc to parse")
    ap.add_argument("--question", default=None, help="question to answer over the parsed incident")
    args = ap.parse_args()

    doc = args.doc or repo_path("data", "golden_set", "raw_docs", "synthetic", "01.docx")
    rec = parse_document(doc, args.parse_system, "synthetic" if args.doc is None else "demo", guard=True)
    observations = rec.get("observations") or []
    print(f"== parse [{args.parse_system}] {os.path.basename(doc)} ==")
    print(f"  schema_ok=True  incident_id={rec['incident_id']}")
    print(f"  occurred_at={rec.get('occurred_at')}  event_type={rec.get('event_type')}")
    print(f"  fault={(rec.get('fault') or {}).get('description')}")

    for i, obs in enumerate(observations):
        print(f"  observation[{i}] facility={obs.get('facility')}")

    print(f"  observations={len(observations)}  evidence={len(rec.get('evidence') or [])}")

    index, records_by_id = index_records([rec])
    facilities = " ".join(str(obs.get("facility") or "").strip() for obs in observations).strip()
    question = args.question or f"Что произошло в этом технологическом нарушении? {facilities}".strip()
    clean, removed = sanitize_question(question)
    resp = qa.answer(args.system, clean, index, records_by_id)
    print(f"== qa [{args.system}] ==")

    for snippet in removed:
        print(f"  [guardrail removed: {snippet}]")

    print(f"  question: {question}")
    print(f"  status: {resp.get('status')}")
    print(f"  answer: {resp.get('answer')}")

    for c in resp.get("citations", []):
        print(f"  cite: {c.get('incident_id')}")


if __name__ == "__main__":
    main()
