import sys

import pytest
from docx import Document

import llm_judge
from scripts import run_all
from utils import read_csv_rows


def test_synthetic_qa_uses_records_saved_by_parsing(tmp_path, monkeypatch):
    doc = Document()
    doc.add_paragraph("Отключение линии от защиты.")
    source = tmp_path / "sample.docx"
    doc.save(source)
    monkeypatch.setattr(run_all, "raw_docs", lambda corpus: [str(source)])
    gold = {"sample.docx": {"incident_id": "SYNTHETIC-sample", "source_file_id": "sample.docx",
                            "evidence": [{"chunk": {"source_file_id": "sample.docx", "section": "s",
                                                    "page": 1, "text": "Отключение линии от защиты."},
                                           "field_paths": ["/event_summary"]}]}}
    monkeypatch.setattr(run_all, "gold_records", lambda corpus: gold)
    monkeypatch.setattr(run_all, "questions", lambda corpus: {
        "Q1": {"question_id": "Q1", "question": "Что произошло?", "expected_status": "answered"}
    })

    def answer(system, question, index, records, **kwargs):
        assert list(records) == ["SYNTHETIC-sample"]
        evidence = records["SYNTHETIC-sample"]["evidence"][0]
        return {"schema_version": "1.0", "status": "answered", "answer": "Отключение.",
                "citations": [{"incident_id": "SYNTHETIC-sample", "evidence": evidence}]}

    monkeypatch.setattr(run_all.qa, "answer", answer)
    args = ["run_all", "--dataset", "synthetic", "--out", str(tmp_path), "--systems", "baseline", "--stage"]

    def run(stage):
        monkeypatch.setattr(sys, "argv", [*args, stage])
        run_all.main()

    with pytest.raises(SystemExit, match="qa-records"):
        run("qa")

    run("parsing")
    monkeypatch.setattr(run_all, "parse_document", lambda *args: pytest.fail("Synthetic QA rebuilt the same records"))
    run("qa-records")

    monkeypatch.setattr(run_all, "parse_set", lambda *args: pytest.fail("QA repeated parsing"))
    run("qa")

    result = read_csv_rows(tmp_path / "synthetic" / "results_qa.csv")[0]
    assert result["qa_answered"] == "1"
    assert result["qa_answered_with_grounded_quote"] == "1"

    monkeypatch.setattr(sys, "argv", [*args, "qa", "--no-guard"])

    with pytest.raises(SystemExit, match="sanitizer settings"):
        run_all.main()


def test_failed_qa_call_gets_no_schema_or_judge_credit(tmp_path, monkeypatch):
    rows = {"Q1": {"question_id": "Q1", "question": "Что произошло?",
                   "expected_status": "insufficient_evidence"}}

    def fail(*args, **kwargs):
        raise RuntimeError("model unavailable")

    monkeypatch.setattr(run_all.qa, "answer", fail)
    responses, rankings, failures = run_all.run_qa("v1", [], tmp_path, False, True, 5, rows)

    assert failures == 1
    score = run_all.score_qa(responses, rankings, [], 5, list(rows.values()))
    assert score["qa_schema_valid"] == score["qa_status_accuracy"] == 0
    assert run_all.judge_qa(responses, tmp_path, False, rows)["qa_judge_failures"] == 1


def test_incomplete_parsing_judgment_is_counted_as_failure(tmp_path, monkeypatch):
    gold = {"example.docx": {"source_file_id": "example.docx", "event_type": "short_circuit"}}
    pred = {"example.docx": {"source_file_id": "example.docx", "event_type": "other"}}
    monkeypatch.setattr(llm_judge, "complete", lambda *args, **kwargs: "{}")
    assert run_all.judge_parsing(gold, pred, tmp_path, False)["parsing_judge_failures"] == 1
