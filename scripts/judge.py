import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from evaluation import (  # noqa: E402
    JUDGE_PARSE_VERSION, JUDGE_QA_VERSION, is_judge_score, judge_parsing_record, judge_qa_answer,
    parsing_judge_key, qa_judge_key,
)
from utils import gold_records, load_json_by_name, questions, read_json, write_json  # noqa: E402


def _keep_verdict(path, rubric, key, force, valid):
    if force:
        return False

    try:
        verdict = read_json(path)
    except (OSError, ValueError):
        return False
    return (isinstance(verdict, dict) and verdict.get("rubric") == rubric
            and verdict.get("input_fingerprint") == key and valid(verdict))


def cmd_parsing(args) -> None:
    gold, preds = gold_records("synthetic" if args.dataset == "synthetic" else "parsing"), load_json_by_name(args.pred_dir)
    failed = 0

    for sid in sorted(gold):
        out_path = os.path.join(args.out, sid + ".json")

        if sid not in preds:
            print("no prediction", sid)
            failed += 1
            continue

        key = parsing_judge_key(gold[sid], preds[sid])
        if _keep_verdict(out_path, JUDGE_PARSE_VERSION, key, args.force, lambda v: v.get("judge_missing") == []):
            continue
        v = judge_parsing_record(gold[sid], preds[sid])
        write_json(out_path, v)
        print(sid, "judge_missing", len(v["judge_missing"]))
        failed += bool(v["judge_missing"])

    if failed:
        raise SystemExit(f"Could not complete parsing judgments for {failed} document(s)")


def cmd_qa(args) -> None:
    rows, preds = questions("synthetic" if args.dataset == "synthetic" else "qa"), load_json_by_name(args.pred_dir)
    failed = 0

    for qid, row in rows.items():
        out_path = os.path.join(args.out, qid + ".json")
        if qid not in preds:
            print("no response", qid)
            failed += 1
            continue
        key = qa_judge_key(row["question"], row, preds[qid])
        if _keep_verdict(out_path, JUDGE_QA_VERSION, key, args.force, lambda v: is_judge_score(v.get("answer_score"))):
            continue
        v = judge_qa_answer(row["question"], row, preds[qid])
        write_json(out_path, v)
        print(qid, v["judged_by"], v["answer_score"])
        failed += not is_judge_score(v["answer_score"])

    if failed:
        raise SystemExit(f"Could not complete QA judgments for {failed} question(s)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["parsing", "qa"])
    ap.add_argument("--pred-dir")
    ap.add_argument("--out")
    ap.add_argument("--dataset", choices=["default", "synthetic"], default="default")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    required = {"parsing": ("pred_dir", "out"), "qa": ("pred_dir", "out")}
    missing = [f"--{name.replace('_', '-')}" for name in required[args.mode] if not getattr(args, name)]

    if missing:
        ap.error(f"{args.mode} requires {', '.join(missing)}")

    {"parsing": cmd_parsing, "qa": cmd_qa}[args.mode](args)


if __name__ == "__main__":
    main()