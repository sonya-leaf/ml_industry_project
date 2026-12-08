import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import qa  # noqa: E402
from evaluation import answered_with_grounded_quote, citation_grounding, parse_ids_list, recall_at_k  # noqa: E402
from guardrails import sanitize_question  # noqa: E402
from qa.retrieve import RecordingIndex, index_records  # noqa: E402
from scripts.run import SYSTEMS  # noqa: E402
from utils import load_records, questions, repo_path, require_valid, write_json  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="Run one question through the QA pipeline")
    ap.add_argument("records", help="IncidentRecord JSON file, corpus JSON, or directory of JSON files")
    inputs = ap.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--question", help="free-form question")
    inputs.add_argument("--question-id", help="question ID from the selected dataset")
    ap.add_argument("--dataset", choices=("default", "synthetic"), default="default")
    ap.add_argument("--system", choices=SYSTEMS, default="v1")
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--no-expand", action="store_true", help="disable abbreviation expansion in hybrid retrieval")
    ap.add_argument("--out", help="write the JSON diagnostic to this path")
    args = ap.parse_args()

    if args.top_k < 1:
        ap.error("--top-k must be positive")

    records = [require_valid(record, "incident_record") for record in load_records(args.records)]

    if not records:
        ap.error(f"No IncidentRecord JSON files in {args.records}")

    index, records_by_id = index_records(records, expand=not args.no_expand)
    gold_ids = []
    qid = args.question_id or "adhoc"
    question = args.question

    if args.question_id:
        row = questions("synthetic" if args.dataset == "synthetic" else "qa").get(qid)
        if row is None:
            ap.error(f"Unknown question ID {qid!r} in the selected dataset")
        question = row["question"]
        gold_ids = parse_ids_list(row.get("relevant_incident_ids"))

    clean, removed = sanitize_question(question)
    recording_index = RecordingIndex(index)
    response = qa.answer(args.system, clean, recording_index, records_by_id, top_k=args.top_k, source_id=qid)
    ids = recording_index.ranked(args.top_k)
    out_path = args.out or repo_path("out", f"test_qa_{qid}.json")
    write_json(out_path, {"question_id": qid, "system": args.system, "retrieved": ids, "response": response})

    print("records", len(records))
    print("guardrail_removed_spans", len(removed))
    print("retrieved", ids)

    if gold_ids:
        print("gold", gold_ids, f"recall@{args.top_k}", round(recall_at_k(ids, gold_ids, args.top_k), 3))

    print("status", response["status"])
    print("citations", len(response["citations"]), "grounding", citation_grounding([response], records_by_id))
    grounded, answered = answered_with_grounded_quote([response], records_by_id)
    print(f"answered_with_grounded_quote {grounded}/{answered}")
    print("wrote", out_path)


if __name__ == "__main__":
    main()
