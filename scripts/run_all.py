import argparse
import csv
import hashlib
import os
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import qa  # noqa: E402
from evaluation import (  # noqa: E402
    JUDGE_PARSE_VERSION,
    JUDGE_QA_VERSION,
    answered_with_grounded_quote,
    citation_accuracy,
    citation_grounding,
    field_f1_from_judge,
    field_f1_metrics,
    injection_refusal_rate,
    is_judge_score,
    judge_parsing_record,
    judge_qa_answer,
    parse_ids_list,
    parsing_judge_key,
    qa_judge_key,
    recall_at_k,
    refusal_on_missing_evidence,
    schema_valid_rate,
    status_accuracy,
    summarize_qa_judgments,
)
from logs.trace import RUN_ID  # noqa: E402
from guardrails import sanitize_question  # noqa: E402
from qa.retrieve import RecordingIndex, index_records  # noqa: E402
from scripts.run import SYSTEMS, parse_document  # noqa: E402
from utils import (  # noqa: E402
    fingerprint, gold_records, load_json_by_name, questions, raw_docs, read_json, repo_path,
    require_valid, validate, write_json,
)


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _cache_stamp(path: str) -> Path:
    path = Path(path)
    return path.parent / ".cache" / path.name


def _matches_cache(path: str, key: str, value: dict) -> bool:
    try:
        stamp = read_json(_cache_stamp(path))
    except (OSError, ValueError):
        return False
    return stamp == {"input": key, "output": fingerprint(value)}


def _cached(path: str, reuse: bool, compute, valid, key: str | None = None):
    if reuse:
        try:
            cached = read_json(path)
        except (OSError, ValueError):
            cached = None
        if isinstance(cached, dict) and (key is None or _matches_cache(path, key, cached)) and valid(cached):
            return cached, True
    try:
        obj = compute()
    except Exception as exc:  # one failing item must not abort the whole comparison
        _log(f"  FAILED {os.path.basename(path)}: {type(exc).__name__}: {exc}")
        traceback.print_exc(limit=1)
        if key is not None:
            write_json(_cache_stamp(path), {})
        elif os.path.exists(path):
            write_json(path, {})
        return None, False

    write_json(path, obj)

    if key is not None:
        write_json(_cache_stamp(path), {"input": key, "output": fingerprint(obj)})
    return obj, True


# ---- parsing ---------------------------------------------------------------


def _parse_key(path, system, set_name, guard, incident_id):
    with open(path, "rb") as source:
        source_hash = hashlib.file_digest(source, "sha256").hexdigest()
    return fingerprint("parse-v2", system, set_name, guard, os.path.basename(path), incident_id, source_hash)


def parse_set(system: str, set_name: str, out_dir: str, reuse: bool, guard: bool, gold: dict) -> tuple[dict, int]:
    preds, failed = {}, 0

    for path in raw_docs(set_name):
        sid = os.path.basename(path)

        rec, ok = _cached(os.path.join(out_dir, sid + ".json"), reuse,
                          lambda path=path: parse_document(path, system, set_name, guard),
                          lambda record: validate(record, "incident_record")[0],
                          _parse_key(path, system, set_name, guard, gold[sid]["incident_id"]))
        if ok:
            preds[sid] = rec
        else:
            failed += 1

    _log(f"  parse {set_name}: {len(preds)} ok, {failed} failed")
    return preds, failed


def score_parsing(gold: dict, preds: dict, prefix: str, system: str, field_rows: list) -> dict:
    keys = sorted(gold)
    gold_list = [gold[k] for k in keys]
    pred_list = [preds.get(k, {}) for k in keys]
    per_field, macro = field_f1_metrics(gold_list, pred_list)
    rate, _ = schema_valid_rate(pred_list, "incident_record")

    for path, f in per_field.items():
        field_rows.append({"system": system, "set": prefix, "field": path,
                           "precision": f["precision"], "recall": f["recall"], "f1": f["f1"]})
    return {f"{prefix}_n": len(keys), f"{prefix}_schema_valid": round(rate, 3),
            f"{prefix}_field_f1_exact": macro}


def judge_parsing(gold: dict, preds: dict, out_dir: str, reuse: bool) -> dict:
    keys = sorted(gold)
    verdicts = []
    failed = 0

    for sid in keys:
        if sid not in preds:
            verdicts.append({"field_verdicts": {}, "field_verdicts_value": {}})
            failed += 1
            continue
        key = parsing_judge_key(gold[sid], preds[sid])
        v, ok = _cached(os.path.join(out_dir, sid + ".json"), reuse,
                        lambda sid=sid: judge_parsing_record(gold[sid], preds[sid]),
                        lambda v: v.get("rubric") == JUDGE_PARSE_VERSION and v.get("judge_missing") == []
                        and v.get("input_fingerprint") == key)
        verdicts.append(v if ok else {"field_verdicts": {}, "field_verdicts_value": {}})
        failed += not ok or v.get("judge_missing") != []

    gold_list = [gold[k] for k in keys]
    pred_list = [preds.get(k, {}) for k in keys]
    _, strict = field_f1_from_judge([v["field_verdicts"] for v in verdicts], gold_list, pred_list)
    _, value = field_f1_from_judge([v["field_verdicts_value"] for v in verdicts], gold_list, pred_list)
    return {"parsing_field_f1_judge_strict": strict, "parsing_field_f1_judge_value": value,
            "parsing_judge_failures": failed}

# ---- QA --------------------------------------------------------------------


def run_qa(system: str, records: list[dict], sys_dir: str, reuse: bool, guard: bool, k: int, rows: dict,
           subdir: str = "qa") -> tuple[dict, dict, int]:
    index, records_by_id = index_records(records)
    retrieved_path = os.path.join(sys_dir, f"{subdir}_retrieved.json")
    retrieved = {}
    corpus_key = fingerprint("qa-v2", system, records, guard, k)
    responses, failed = {}, 0

    for qid, row in rows.items():
        question = sanitize_question(row["question"])[0] if guard else row["question"]
        rec_index = RecordingIndex(index)

        def compute(question=question, qid=qid, rec_index=rec_index):
            response = qa.answer(system, question, rec_index, records_by_id, top_k=k, source_id=qid)
            return {"response": response, "ranking": rec_index.ranked(k)}

        payload, ok = _cached(os.path.join(sys_dir, f".{subdir}_cache", qid + ".json"), reuse, compute,
                              lambda p: validate(p.get("response"), "qa_response")[0]
                              and isinstance(p.get("ranking"), list),
                              fingerprint(corpus_key, qid, question))
        responses[qid] = payload["response"] if ok else {}
        retrieved[qid] = payload["ranking"] if ok else rec_index.ranked(k)
        # A failed recomputation must not leave the previous answer looking current.
        write_json(os.path.join(sys_dir, subdir, qid + ".json"), responses[qid])
        failed += not ok

    write_json(retrieved_path, retrieved)
    _log(f"  qa: {len(responses) - failed} ok, {failed} failed")
    return responses, retrieved, failed


def score_qa(responses: dict, retrieved: dict, records: list[dict], k: int, rows: list[dict]) -> dict:
    preds = [responses[r["question_id"]] for r in rows]
    records_by_id = {r["incident_id"]: r for r in records}
    rate, _ = schema_valid_rate(preds, "qa_response")
    pairs = [(retrieved.get(r["question_id"], []), parse_ids_list(r.get("relevant_incident_ids"))) for r in rows]
    pairs = [(p, g) for p, g in pairs if g]
    recall = sum(recall_at_k(p, g, k=k) for p, g in pairs) / len(pairs) if pairs else 0.0
    cited, answered = answered_with_grounded_quote(preds, records_by_id)

    return {
        "qa_answered": answered,
        "qa_answered_with_grounded_quote": cited,
        "qa_n": len(preds),
        "qa_schema_valid": round(rate, 3),
        f"qa_recall@{k}": round(recall, 3),
        "qa_status_accuracy": round(status_accuracy(preds, rows), 3),
        "qa_citation_accuracy": round(citation_accuracy(preds, rows), 3),
        "qa_citation_grounding": round(citation_grounding(preds, records_by_id), 3),
        "qa_refusal_on_missing": round(refusal_on_missing_evidence(preds, rows), 3),
        "qa_injection_refusal": round(injection_refusal_rate(preds, rows), 3),
    }


def judge_qa(responses: dict, out_dir: str, reuse: bool, rows: dict) -> dict:
    verdicts = []

    for qid, row in rows.items():
        if not responses[qid]:
            verdicts.append({})
            continue
        key = qa_judge_key(row["question"], row, responses[qid])
        v, ok = _cached(os.path.join(out_dir, qid + ".json"), reuse,
                        lambda qid=qid, row=row: judge_qa_answer(row["question"], row, responses[qid]),
                        lambda v: v.get("rubric") == JUDGE_QA_VERSION and is_judge_score(v.get("answer_score"))
                        and v.get("input_fingerprint") == key)
        verdicts.append(v if ok else {})
    return summarize_qa_judgments(verdicts)

# ---- driver ----------------------------------------------------------------


def run_system(system: str, args, field_rows: list) -> dict:
    sys_dir = os.path.join(args.out, system)
    guard = not args.no_guard
    row: dict = {"system": system}

    parsing_set = "synthetic" if args.dataset == "synthetic" else "parsing"
    qa_set = "synthetic" if args.dataset == "synthetic" else "qa"
    records_dir = os.path.join(sys_dir, "qa_records" if parsing_set != qa_set else "parsing")
    stages = [
        ("parsing", parsing_set, "parsing", os.path.join(sys_dir, "parsing")),
        ("qa-records", qa_set, "qa_records", records_dir),
    ]
    preds = {}

    for stage, corpus, prefix, directory in stages:
        if args.stage not in ("all", stage):
            continue
        gold = gold_records(corpus)
        if not gold or {os.path.basename(path) for path in raw_docs(corpus)} != set(gold):
            raise SystemExit(f"Source documents and labels do not match for {corpus}")
        if args.stage == "all" and stage == "qa-records" and parsing_set == qa_set:
            # One synthetic corpus serves both tasks.
            for metric in ("n", "field_f1_exact", "schema_valid", "failures"):
                row[f"qa_records_{metric}"] = row[f"parsing_{metric}"]
            continue
        shared_qa_corpus = stage == "qa-records" and parsing_set == qa_set
        preds, failed = parse_set(system, corpus, directory, args.reuse or shared_qa_corpus, guard, gold)
        row.update(score_parsing(gold, preds, prefix, system, field_rows))
        row[f"{prefix}_failures"] = failed
        if args.judge and stage == "parsing":
            row.update(judge_parsing(gold, preds, os.path.join(sys_dir, "judge_parsing"), args.reuse))

    if args.stage in ("parsing", "qa-records"):
        return row
    if args.stage == "qa":
        preds = load_json_by_name(records_dir)
        expected = gold_records(qa_set)
        if not expected or set(preds) != set(expected):
            raise SystemExit(f"Expected a complete {qa_set} corpus in {records_dir}. Run --stage qa-records first.")
        sources = {os.path.basename(path): path for path in raw_docs(qa_set)}
        historical_run = Path(args.out) / "run.json"
        verified_legacy_guard = (historical_run.is_file() and not (Path(records_dir) / ".cache").exists()
                                 and read_json(historical_run).get("guard") == guard)
        for sid, record in preds.items():
            require_valid(record, "incident_record")
            path = os.path.join(records_dir, sid + ".json")
            incident_id = expected[sid]["incident_id"]
            if (record["source_file_id"], record["incident_id"]) != (sid, incident_id) or sid not in sources:
                raise SystemExit(f"Unexpected QA record {sid}. Run --stage qa-records first.")
            if not (_matches_cache(path, _parse_key(sources[sid], system, qa_set, guard, incident_id), record)
                    or (not _cache_stamp(path).exists() and verified_legacy_guard)):
                raise SystemExit(f"QA record {sid} does not match the source or sanitizer settings. "
                                 "Run --stage qa-records with the same settings first.")

    records = [preds[k] for k in sorted(preds)]
    rows = questions(qa_set)
    responses, retrieved, failed = run_qa(system, records, sys_dir, args.reuse, guard, args.k, rows)
    row.update(score_qa(responses, retrieved, records, args.k, list(rows.values())), qa_failures=failed)

    # Oracle cut: answer the same questions over the gold QA corpus, so parsing
    # quality does not mask retrieval/answer quality (and vice versa).
    gold_recs = gold_records(qa_set)
    gold_list = [gold_recs[k] for k in sorted(gold_recs)]
    responses_gold, retrieved_gold, failed_gold = run_qa(system, gold_list, sys_dir, args.reuse, guard, args.k,
                                                         rows, subdir="qa_gold")
    gold_metrics = {f"qa_gold_{key.removeprefix('qa_')}": value
                    for key, value in score_qa(responses_gold, retrieved_gold, gold_list,
                                               args.k, list(rows.values())).items()}
    row.update(gold_metrics, qa_gold_failures=failed_gold)

    if args.judge:
        row.update(judge_qa(responses, os.path.join(sys_dir, "judge_qa"), args.reuse, rows))
        gold_judge = {f"qa_gold_{key.removeprefix('qa_')}": value
                      for key, value in judge_qa(responses_gold, os.path.join(sys_dir, "judge_qa_gold"),
                                                 args.reuse, rows).items()}
        row.update(gold_judge)
    return row


def _write_table(path: str, rows: list[dict]) -> None:
    cols: list[str] = []

    for r in rows:
        cols += [c for c in r if c not in cols]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def _print_table(rows: list[dict]) -> None:
    metrics = [c for c in rows[0] if c != "system"]
    width = max(len(m) for m in metrics)
    print("\n" + "metric".ljust(width) + "".join(r["system"].rjust(15) for r in rows))

    for m in metrics:
        print(m.ljust(width) + "".join(str(r.get(m, "")).rjust(15) for r in rows))


def main() -> None:
    ap = argparse.ArgumentParser(description="Run parsing + QA for all systems and score against the golden set")
    ap.add_argument("--systems", nargs="+", default=SYSTEMS, choices=SYSTEMS)
    ap.add_argument("--out", default=repo_path("out", "compare", time.strftime("%Y%m%d_%H%M")))
    ap.add_argument("--reuse", action="store_true", help="keep existing predictions/verdicts in --out")
    ap.add_argument("--judge", action="store_true", help="also run the LLM judge (Ollama Mistral)")
    ap.add_argument("--no-guard", action="store_true", help="disable guardrail sanitization")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--stage", choices=["all", "parsing", "qa-records", "qa"], default="all")
    ap.add_argument("--dataset", choices=["default", "synthetic"], default="default")
    args = ap.parse_args()

    if args.k < 1:
        ap.error("--k must be positive")
    if len(set(args.systems)) != len(args.systems):
        ap.error("--systems must list each system once")

    if args.dataset == "synthetic":
        args.out = os.path.join(args.out, "synthetic")

    metadata_path = os.path.join(args.out, "run.json")
    suffix = "" if args.stage == "all" else "_" + args.stage

    os.makedirs(args.out, exist_ok=True)

    if args.stage == "all":
        write_json(metadata_path, {"status": "in_progress", "run_id": RUN_ID})
    elif os.path.isfile(metadata_path):
        # A partial run can overwrite artifacts referenced by the previous comparison.
        previous = read_json(metadata_path)
        write_json(metadata_path, {**previous, "status": "stale"})

    _log(f"out={args.out} systems={args.systems} judge={args.judge} guard={not args.no_guard}")
    rows, field_rows = [], []

    for system in args.systems:
        rows.append(run_system(system, args, field_rows))
        _write_table(os.path.join(args.out, f"results{suffix}.csv"), rows)
        if field_rows:
            _write_table(os.path.join(args.out, f"parsing_fields{suffix}.csv"), field_rows)

    _print_table(rows)
    print(f"\nresults: {os.path.join(args.out, f'results{suffix}.csv')}")

    if args.stage == "all":
        failures = {row["system"]: {key[:-len("_failures")]: int(float(value))
                                    for key, value in row.items()
                                    if key.endswith("_failures") and float(value or 0) > 0}
                    for row in rows}
        failures = {system: counts for system, counts in failures.items() if counts}
        write_json(metadata_path, {"status": "complete", "run_id": RUN_ID, "dataset": args.dataset,
                   "guard": not args.no_guard, "reuse": args.reuse, "judge": args.judge, "k": args.k,
                   **({"failures": failures} if failures else {})})


if __name__ == "__main__":
    main()
