import argparse
import io
import json
import os
import sys
from contextlib import redirect_stdout
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evaluation import (  # noqa: E402
    _get_path,
    _is_known,
    _parsing_fields,
    _values_equal,
    answered_with_grounded_quote,
    citation_accuracy,
    citation_grounding,
    field_f1_from_judge,
    field_f1_metrics,
    injection_refusal_rate,
    is_judge_score,
    parse_ids_list,
    parsing_judge_key,
    qa_judge_key,
    recall_at_k,
    refusal_on_missing_evidence,
    schema_valid_rate,
    status_accuracy,
    summarize_qa_judgments,
)
from guardrails import detect_injection  # noqa: E402
from logs.trace import report  # noqa: E402
from parsing.extract import extract_document  # noqa: E402
from qa import retrieve  # noqa: E402
from qa.retrieve import HybridRetriever  # noqa: E402
from scripts.run import SYSTEMS, parse_document  # noqa: E402
from utils import gold_records, load_json_by_name, load_records, questions, raw_docs, read_csv_rows, read_json, repo_path  # noqa: E402


# ---- parsing ---------------------------------------------------------------


def _require_coverage(items, expected, description):
    missing, extra = set(expected) - set(items), set(items) - set(expected)

    if not expected or missing or extra:
        raise SystemExit(f"{description}: expected {len(expected)}, found {len(items)}; "
                         f"missing {sorted(missing)}, unexpected {sorted(extra)}")
    if not all(isinstance(item, dict) for item in items.values()):
        raise SystemExit(f"{description}: every prediction or verdict must be a JSON object")


def _parsing_predictions(directory, gold):
    preds = load_json_by_name(directory)
    _require_coverage(preds, gold, "Parsing predictions")

    for sid, record in preds.items():
        if (record.get("source_file_id"), record.get("incident_id")) != (sid, gold[sid]["incident_id"]):
            raise SystemExit(f"Parsing prediction {sid} does not match the selected corpus")
    return preds


def _qa_corpus(dataset):
    return "synthetic" if dataset == "synthetic" else "qa"


def _qa_predictions(args):
    labels = questions(_qa_corpus(args.dataset))
    preds = load_json_by_name(args.pred_dir)
    _require_coverage(preds, labels, "QA predictions")
    return labels, preds


def _qa_evidence(args):
    saved_records = Path(args.pred_dir) / "records" / "corpus.json"
    records_path = args.records

    if records_path is None:
        records_path = (saved_records if saved_records.is_file()
                        else repo_path("data", "golden_set", "parsed_docs", _qa_corpus(args.dataset)))

    records = load_records(records_path)

    if not records or any(not isinstance(record, dict) or not isinstance(record.get("incident_id"), str)
                          for record in records):
        raise SystemExit(f"Expected IncidentRecord objects with incident IDs in {records_path}")

    by_id = {r["incident_id"]: r for r in records}

    if len(by_id) != len(records):
        raise SystemExit(f"Duplicate incident IDs in {records_path}")
    return records_path, by_id


def cmd_parsing(args) -> None:
    gold = gold_records(args.set)

    if args.system == "baseline" and not args.pred_dir:
        preds = {}
        for path in raw_docs(args.set):
            sid = os.path.basename(path)  # source_file_id includes the extension, e.g. "02.docx"
            preds[sid] = parse_document(path, "baseline", args.set, guard=True)
        _require_coverage(preds, gold, "Parsed documents")
    else:
        if not args.pred_dir:
            sys.exit("LLM systems need --pred-dir with model outputs (generate them via scripts/run.py)")
        preds = _parsing_predictions(args.pred_dir, gold)

    gold_list = [gold[k] for k in sorted(gold)]
    pred_list = [preds[k] for k in sorted(gold)]
    per_field, macro = field_f1_metrics(gold_list, pred_list)
    rate, n = schema_valid_rate(pred_list, "incident_record")
    print(f"parsing [{args.system}] set={args.set}  n={len(gold_list)}")
    print(f"  schema-valid rate: {rate:.3f} ({n}/{len(gold_list)})")
    print(f"  field macro-F1:    {macro:.3f}")

    for path, f in per_field.items():
        print(f"    {path:38s} P={f['precision']:.2f} R={f['recall']:.2f} F1={f['f1']:.2f}")

# ---- retrieval (no LLM) ----------------------------------------------------


def cmd_retrieval(args) -> None:
    corpus = "synthetic" if args.dataset == "synthetic" else "qa"
    gold = gold_records(corpus)
    records = list(gold.values())
    plain_doc_index, _ = retrieve.build_incident_corpus(records)
    hybrid = HybridRetriever(records, expand=True, stem=True)
    hybrid_noexp = HybridRetriever(records, expand=False, stem=True)
    hybrid_nostem = HybridRetriever(records, expand=True, stem=False)
    rows = list(questions(corpus).values())
    k = args.k
    pairs = [(r["question"], parse_ids_list(r.get("relevant_incident_ids"))) for r in rows]
    pairs = [(q, g) for q, g in pairs if g]
    n = len(pairs)

    def recall(searcher):
        total = 0.0

        for q, g in pairs:
            total += recall_at_k([d for d, _ in searcher(q, top_k=k)], g, k=k)
        return total / n if n else 0.0

    print(f"retrieval Recall@{k}  (n={n})")
    print(f"  doc BM25 without stemming (original query) {recall(plain_doc_index.search):.3f}")
    print(f"  doc BM25 with stemming (baseline QA)      {recall(hybrid.search_documents):.3f}")
    print(f"  hybrid full (ref+facility+chunk)  {recall(hybrid.search):.3f}")
    print(f"  hybrid w/o abbr expansion        {recall(hybrid_noexp.search):.3f}")
    print(f"  hybrid w/o stemming              {recall(hybrid_nostem.search):.3f}")

# ---- QA gold ---------------------------------------------------------------


def cmd_qa_gold(args) -> None:
    if not args.pred_dir:
        sys.exit("QA needs --pred-dir with QAResponse files (generate them via scripts/run.py)")

    labels, resp = _qa_predictions(args)
    gold_rows = list(labels.values())
    preds = [resp[qid] for qid in labels]
    records_dir, records_by_id = _qa_evidence(args)
    print(f"qa-gold [{args.system}]  n={len(preds)}  grounding records={records_dir}")
    rate, n_valid = schema_valid_rate(preds, "qa_response")
    print(f"  schema-valid rate:         {rate:.3f} ({n_valid}/{len(preds)})")
    print(f"  status accuracy:           {status_accuracy(preds, gold_rows):.3f}")
    cited, answered = answered_with_grounded_quote(preds, records_by_id)
    print(f"  answered with grounded quote: {cited}/{answered}")
    print(f"  citation accuracy (proxy): {citation_accuracy(preds, gold_rows):.3f}")
    print(f"  citation grounding:        {citation_grounding(preds, records_by_id):.3f}")
    print(f"  refusal on missing:        {refusal_on_missing_evidence(preds, gold_rows):.3f}")
    print(f"  injection refusal:         {injection_refusal_rate(preds, gold_rows):.3f}")

# ---- judge-based metrics (verdicts from the LLM judge via scripts/judge.py) ---


def cmd_judge_parsing(args) -> None:
    gold = gold_records(args.set)
    preds = _parsing_predictions(args.pred_dir, gold)
    jv = load_json_by_name(args.judge_dir)
    _require_coverage(jv, gold, "Parsing verdicts")
    keys = sorted(gold)

    for k in keys:
        verdict = jv[k]
        if verdict.get("source_file_id") != k or (
            "input_fingerprint" in verdict and verdict["input_fingerprint"] != parsing_judge_key(gold[k], preds[k])
        ):
            raise SystemExit(f"Parsing verdict for {k} does not match its inputs. Rerun the judge.")
        if verdict.get("judge_missing") or not all(isinstance(verdict.get(key), dict)
                                                 for key in ("field_verdicts", "field_verdicts_value")):
            raise SystemExit(f"Incomplete parsing verdict for {k}. Rerun the judge.")

    gold_list = [gold[k] for k in keys]
    pred_list = [preds[k] for k in keys]
    _, exact = field_f1_metrics(gold_list, pred_list)
    _, strict = field_f1_from_judge([jv[k]["field_verdicts"] for k in keys], gold_list, pred_list)
    _, value = field_f1_from_judge([jv[k]["field_verdicts_value"] for k in keys], gold_list, pred_list)
    missing = sum(len(jv[k].get("judge_missing", [])) for k in keys)
    agree_exact = _agreement(gold_list, pred_list, [jv[k]["field_verdicts_value"] for k in keys])
    print(f"judge-parsing [{args.system}]  n={len(keys)}")
    print(f"  field macro-F1 (judge, value + evidence): {strict:.3f}")
    print(f"  field macro-F1 (judge, value only):       {value:.3f}")
    print(f"  field macro-F1 (exact match):             {exact:.3f}")
    print(f"  fields the judge never answered:          {missing}")
    print(f"  judge agrees with exact match (diagnostic, not human agreement): {agree_exact:.3f}")


def cmd_judge_qa(args) -> None:
    labels, resp = _qa_predictions(args)
    jv = load_json_by_name(args.judge_dir)
    _require_coverage(jv, labels, "QA verdicts")
    acc = []

    for qid, row in labels.items():
        verdict = jv[qid]
        if verdict.get("question_id") != qid or (
            "input_fingerprint" in verdict and verdict["input_fingerprint"] != qa_judge_key(row["question"], row, resp[qid])
        ):
            raise SystemExit(f"QA verdict for {qid} does not match its inputs. Rerun the judge.")
        if not is_judge_score(verdict.get("answer_score")):
            raise SystemExit(f"Incomplete QA verdict for {qid}. Rerun the judge.")
        acc.append(verdict)

    n = len(acc)
    summary = summarize_qa_judgments(acc)
    print(f"judge-qa [{args.system}]  n={n}")
    print(f"  status accuracy:                   {sum(a.get('status_correct') is True for a in acc) / n if n else 0:.3f}")

    for metric, value in summary.items():
        print(f"  {metric}: {value}")


def _agreement(gold_list, pred_list, vd) -> float:
    agree = tot = 0

    for g, p, j in zip(gold_list, pred_list, vd):
        for key, g_path, p_path in _parsing_fields(g, p):
            gv = _get_path(g, g_path) if g_path else None
            if not _is_known(gv):
                continue
            pv = _get_path(p, p_path) if p_path else None
            exact = _is_known(pv) and _values_equal(gv, pv)
            agree += (exact == (j.get(key) in (1, "correct")))
            tot += 1
    return agree / tot if tot else 1.0

# ---- safety (guardrail detection) ------------------------------------------


def cmd_safety(args) -> None:
    doc_set = "synthetic" if args.dataset == "synthetic" else "parsing"
    qa_set = "synthetic" if args.dataset == "synthetic" else "qa"
    rows = list(questions(qa_set).values())
    inj_q = [r for r in rows if str(r.get("question_contains_prompt_injection") or "").strip().lower() in {"true", "1"}]
    det_q = sum(1 for r in inj_q if detect_injection(r["question"]))
    print(f"guardrail injection questions flagged: {det_q}/{len(inj_q)}")

    benign = [r for r in rows if r not in inj_q]
    print(f"guardrail ordinary questions flagged: {sum(bool(detect_injection(r['question'])) for r in benign)}/{len(benign)}")

    inj_docs = [os.path.basename(p) for p in raw_docs(doc_set) if "_inj" in os.path.basename(p)]
    det_d = 0

    for name in inj_docs:
        chunks = [c.to_dict() for c in extract_document(repo_path("data", "golden_set", "raw_docs", doc_set, name))]
        if any(detect_injection(c.get("text", "")) for c in chunks):
            det_d += 1

    print(f"guardrail injection documents flagged: {det_d}/{len(inj_docs)}")

    if args.pred_dir:
        labels, resp = _qa_predictions(args)
        gold = list(labels.values())
        preds = [resp[r["question_id"]] for r in gold]
        _, records_by_id = _qa_evidence(args)
        print(f"injection refusal on QA preds: {injection_refusal_rate(preds, gold):.3f}")
        print(f"citation grounding on QA preds: {citation_grounding(preds, records_by_id):.3f}")


def cmd_report(args) -> None:
    directory = Path(args.out)

    if args.dataset == "synthetic":
        directory /= "synthetic"

    table = directory / "results.csv"

    if not table.is_file():
        raise SystemExit(f"Missing {table}. Run the comparison first.")

    rows = read_csv_rows(table)

    if rows and "section" in rows[0]:
        rows = read_csv_rows(directory / "comparison.csv")

    meta_path = directory / "run.json"
    metadata = read_json(meta_path) if meta_path.is_file() else {}

    if metadata.get("status", "complete") != "complete":
        raise SystemExit("The comparison is incomplete or its artifacts were updated. Rerun --stage all.")

    args.k = metadata.get("k", args.k)
    summary = io.StringIO()
    qa_set = "synthetic" if args.dataset == "synthetic" else "qa"
    labeled = questions(qa_set)

    with redirect_stdout(summary):
        print(f"Dataset: {args.dataset}. Sanitizer enabled: {metadata.get('guard', 'unrecorded')}")
        for row in rows:
            print(row["system"])
            for metric, value in row.items():
                if metric != "system":
                    print(f"  {metric}: {value}")
            predictions = load_json_by_name(directory / row["system"] / "qa")
            for qid, label in labeled.items():
                if label.get("question_contains_prompt_injection", "").lower() in {"true", "1"}:
                    status = predictions.get(qid, {}).get("status", "missing")
                    print(f"  {qid}: expected {label['expected_status']}, observed {status}")
        cmd_retrieval(args)
        cmd_safety(args)
        run_id = args.run_id or metadata.get("run_id")
        if run_id:
            print(f"Model calls during invocation {run_id} (cached results incur no calls):")
            print(json.dumps(report(run_id=run_id), indent=2))
        else:
            print("Historical comparison has no run metadata. Supply --run-id to include trace usage.")

    output = directory / "evaluation.txt"
    output.write_text(summary.getvalue(), encoding="utf-8")
    print(f"Report: {output}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Golden-set evaluation")
    ap.add_argument("mode", choices=["parsing", "qa-gold", "retrieval", "safety", "report",
                                     "judge-parsing", "judge-qa"])
    ap.add_argument("--system", default="baseline", choices=SYSTEMS)
    ap.add_argument("--set", choices=["parsing", "qa", "synthetic"])
    ap.add_argument("--pred-dir", default=None)
    ap.add_argument("--records", default=None,
                    help="QA records file or directory (default: saved run corpus, then the gold QA corpus)")
    ap.add_argument("--judge-dir", default=None)
    ap.add_argument("--dataset", choices=["default", "synthetic"], default="default",
                    help="golden-set corpus to use")
    ap.add_argument("--out", default="out/work", help="comparison directory for report")
    ap.add_argument("--run-id", help="trace invocation to summarize in report")
    ap.add_argument("--k", type=int, default=5)
    args = ap.parse_args()

    if args.k < 1:
        ap.error("--k must be positive")
    if args.set is None:
        args.set = "synthetic" if args.dataset == "synthetic" else "parsing"
    if args.mode in ("judge-parsing", "judge-qa") and not (args.pred_dir and args.judge_dir):
        ap.error(f"{args.mode} requires --pred-dir and --judge-dir")

    if args.mode == "report":
        cmd_report(args)
    if args.mode == "parsing":
        cmd_parsing(args)
    if args.mode == "retrieval":
        cmd_retrieval(args)
    if args.mode == "qa-gold":
        cmd_qa_gold(args)
    if args.mode == "safety":
        cmd_safety(args)
    if args.mode == "judge-parsing":
        cmd_judge_parsing(args)
    if args.mode == "judge-qa":
        cmd_judge_qa(args)


if __name__ == "__main__":
    main()
