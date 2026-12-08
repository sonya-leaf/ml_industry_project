import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import parsing  # noqa: E402
import qa  # noqa: E402
import parsing.v1  # noqa: E402
import parsing.v2  # noqa: E402
import qa.baseline  # noqa: E402
import qa.v1  # noqa: E402
import qa.v2  # noqa: E402
from guardrails import add_warning, sanitize_question  # noqa: E402
from parsing.extract import extract_document, prepare_chunks  # noqa: E402
from qa.retrieve import index_records  # noqa: E402
from utils import load_records, questions, raw_docs, read_json, repo_path, require_valid, write_json  # noqa: E402

DATA = repo_path("data", "golden_set")
SYSTEMS = ("baseline", "v1", "v2")


# ---- offline mock LLM ------------------------------------------------------


def _mock_complete(system, user, **kw):
    ver = kw.get("system_version", "")

    if ver.startswith("qa.reformulate"):
        q = user.split("Question:", 1)[-1].split("\n", 1)[0].strip() or "вопрос"
        return json.dumps([q])
    if ver.startswith("qa.v2"):
        has_evidence = any(line.startswith('{"id": "E1",') for line in user.splitlines())
        if has_evidence:
            return '{"status":"answered","answer":"по данным записи","citation_ids":["E1"]}'
        return '{"status":"insufficient_evidence","answer":"нет данных","citation_ids":[]}'
    if ver.startswith("qa."):
        context = user.partition("\n\nAvailable records:\n")[2]
        for line in context.splitlines():
            if line.startswith("{"):
                record = json.loads(line)
                if record.get("evidence"):
                    return json.dumps({
                        "status": "answered", "answer": "по данным записи",
                        "citations": [{"incident_id": record["incident_id"], "evidence": record["evidence"][0]}],
                    }, ensure_ascii=False)
        return '{"status":"insufficient_evidence","answer":"нет данных","citations":[]}'
    # parsing: minimal valid record (build_record_from_output fills schema/ids)
    return json.dumps({"report_stage": "unknown", "occurred_at": None, "event_type": "unknown",
                       "fault": None, "observations": [], "warnings": [], "evidence": []})


def _apply_mock() -> None:
    for mod in (qa.baseline, qa.v1, qa.v2, parsing.v1, parsing.v2):
        mod.complete = _mock_complete

    print("[mock] using offline LLM stub (not a real model)")


# ---- parsing ---------------------------------------------------------------


def _incident_id(sid: str, set_name: str) -> str:
    stem = os.path.splitext(sid)[0]
    gold = os.path.join(DATA, "parsed_docs", set_name, stem + ".json")

    if os.path.exists(gold):
        return read_json(gold)["incident_id"]
    return f"{set_name.upper()}-{stem}"


def parse_document(path: str, system: str, set_name: str, guard: bool) -> dict:
    sid = os.path.basename(path)
    chunks, hits = prepare_chunks(extract_document(path, split_pages=system == "v2"), guard)
    return add_warning(parsing.parse(system, chunks, sid, _incident_id(sid, set_name)), hits)


def _parse_docs(system: str, set_name: str, guard: bool) -> dict:
    return {os.path.basename(path): parse_document(path, system, set_name, guard)
            for path in raw_docs(set_name)}


def cmd_parse(args) -> None:
    preds = _parse_docs(args.system, args.set, guard=not args.no_guard)

    if not preds:
        sys.exit(f"No documents in {args.set}")

    for sid, rec in preds.items():
        write_json(os.path.join(args.out, sid + ".json"), rec)

    print(f"[parse] set={args.set} system={args.system} produced={len(preds)}")

# ---- QA --------------------------------------------------------------------


def _run_qa(questions, records, system, guard: bool = True) -> dict:
    index, records_by_id = index_records(records)
    responses = {}

    for qid, question in questions:
        if guard:
            question, _ = sanitize_question(question)
        responses[qid] = qa.answer(system, question, index, records_by_id, source_id=qid)
    return responses


def _save_qa(args, records) -> int:
    corpus = "synthetic" if args.dataset == "synthetic" else "qa"
    rows = [(qid, row["question"]) for qid, row in questions(corpus).items()]
    responses = _run_qa(rows, records, args.system, guard=not args.no_guard)

    write_json(os.path.join(args.out, "records", "corpus.json"), records)

    for qid, resp in responses.items():
        write_json(os.path.join(args.out, qid + ".json"), resp)
    return len(responses)


def cmd_qa(args) -> None:
    records = [require_valid(record, "incident_record") for record in load_records(args.records)]

    if not records:
        sys.exit(f"no IncidentRecord *.json in {args.records!r}; "
                 f"run `run.py parse --dataset {args.dataset} --set "
                 f"{'synthetic' if args.dataset == 'synthetic' else 'qa'} --out {args.records}` first")

    count = _save_qa(args, records)
    print(f"[qa] system={args.system} records={args.records} produced={count}")


def cmd_qa_e2e(args) -> None:
    corpus = "synthetic" if args.dataset == "synthetic" else "qa"
    records = list(_parse_docs(args.parse_system, corpus, not args.no_guard).values())

    if not records:
        sys.exit(f"No documents in {corpus}")

    count = _save_qa(args, records)
    print(f"[qa-e2e] parse={args.parse_system} qa={args.system} "
          f"parsed={len(records)} answered={count}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["parse", "qa", "qa-e2e"])
    ap.add_argument("--system", choices=SYSTEMS, default="v2")
    ap.add_argument("--parse-system", choices=SYSTEMS, default="v2")
    ap.add_argument("--dataset", choices=("default", "synthetic"), default="default")
    ap.add_argument("--set", choices=["parsing", "qa", "synthetic"])
    ap.add_argument("--records", help="parsed IncidentRecords to answer over (default: the selected gold QA corpus)")
    ap.add_argument("--out", default=repo_path("out", "preds"))
    ap.add_argument("--no-guard", action="store_true",
                    help="disable guardrail sanitization (for before/after safety comparison)")
    ap.add_argument("--mock", action="store_true",
                    help="offline: stub the LLM (no model endpoint needed)")
    args = ap.parse_args()

    if args.set is None:
        args.set = "synthetic" if args.dataset == "synthetic" else "parsing"
    if args.records is None:
        corpus = "synthetic" if args.dataset == "synthetic" else "qa"
        args.records = os.path.join(DATA, "parsed_docs", corpus)

    if args.mock:
        _apply_mock()

    os.makedirs(args.out, exist_ok=True)

    if args.mode == "parse":
        cmd_parse(args)
    elif args.mode == "qa":
        cmd_qa(args)
    else:
        cmd_qa_e2e(args)


if __name__ == "__main__":
    main()
