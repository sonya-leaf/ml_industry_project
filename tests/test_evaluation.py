import glob

from evaluation import (
    _align_observations,
    answered_with_grounded_quote,
    citation_grounding,
    f1_at_k,
    field_f1_from_judge,
    field_f1_metrics,
    judge_parsing_record,
    judge_qa_answer,
    mean_metric,
    parse_ids_list,
    precision_at_k,
    recall_at_k,
    schema_valid_rate,
    summarize_qa_judgments,
)
from utils import read_json


def test_recall_precision_f1():
    pred = ["a", "b", "c", "d"]
    gold = ["a", "c"]

    assert recall_at_k(pred, gold, k=2) == 0.5
    assert precision_at_k(pred, gold, k=2) == 0.5
    assert f1_at_k(pred, gold, k=2) == 0.5
    assert recall_at_k(pred, gold) == 1.0  # k=None -> over all predictions


def test_empty_gold():
    assert recall_at_k(["a"], []) == 0.0
    assert precision_at_k(["a"], [], k=1) == 0.0


def test_mean_metric():
    pairs = [(["a"], ["a"]), (["x"], ["a"])]
    assert mean_metric(pairs, recall_at_k, k=1) == 0.5


def test_parse_ids_list():
    assert parse_ids_list('["QA-02","QA-03"]') == ["QA-02", "QA-03"]
    assert parse_ids_list("") == []
    assert parse_ids_list("not json") == []


def test_schema_valid_rate_on_gold():
    objs = [read_json(p) for p in sorted(glob.glob("data/golden_set/parsed_docs/*/*.json"))]
    assert objs, "golden set contains no labeled records"
    rate, n = schema_valid_rate(objs, "incident_record")
    assert n == len(objs)
    assert rate == 1.0


def test_wrong_field_value_counts_against_precision_and_recall():
    gold = [{"event_type": "short_circuit"}] * 2
    predicted = [gold[0], {"event_type": "other"}]
    per_field, _ = field_f1_metrics(gold, predicted)
    assert per_field["event_type"] == {"precision": 0.5, "recall": 0.5, "f1": 0.5}


def test_field_f1_from_judge_credits_semantic_correctness():
    gold = {"occurred_at": "2024-08-29T11:22:00", "event_type": "short_circuit", "observations": []}
    pred = {"occurred_at": "2024-08-29 11:22", "event_type": "short_circuit", "observations": []}
    # judge says both are semantically correct even though occurred_at differs in format
    verdicts = {"occurred_at": "correct", "event_type": "correct"}

    per_field, macro = field_f1_from_judge([verdicts], [gold], [pred])
    assert macro == 1.0
    assert per_field["occurred_at"]["f1"] == 1.0

    # a judge "incorrect" on a known field becomes both FP and FN
    verdicts_bad = {"occurred_at": "incorrect", "event_type": "correct"}
    _, macro_bad = field_f1_from_judge([verdicts_bad], [gold], [pred])
    assert per_field["occurred_at"]["f1"] == 1.0
    assert macro_bad < 1.0


def test_citation_grounding():
    records_by_id = {"QA-01": {"incident_id": "QA-01", "evidence": [
        {"chunk": {"text": "В 11:55 произошло короткое замыкание."}},
        {"chunk": {"text": "АПВ сработало."}},
    ]}}

    grounded = {"citations": [{"incident_id": "QA-01", "evidence": {"chunk": {"text": "короткое замыкание."}}}]}
    fabricated = {"citations": [{"incident_id": "QA-01", "evidence": {"chunk": {"text": "такого текста нет"}}}]}
    mixed = {"citations": [
        {"incident_id": "QA-01", "evidence": {"chunk": {"text": "АПВ сработало."}}},
        {"incident_id": "QA-01", "evidence": {"chunk": {"text": "выдуманный факт"}}},
    ]}

    assert citation_grounding([grounded], records_by_id) == 1.0
    assert citation_grounding([fabricated], records_by_id) == 0.0
    assert citation_grounding([mixed], records_by_id) == 0.5
    assert citation_grounding([{"citations": []}], records_by_id) == 0.0
    responses = [dict(grounded, status="answered"), dict(fabricated, status="answered"),
                 {"status": "answered", "citations": []}, {"status": "insufficient_evidence"}]
    assert answered_with_grounded_quote(responses, records_by_id) == (1, 3)
    assert citation_grounding([responses[0], responses[2], responses[3]], records_by_id) == 0.5


def test_ordinal_qa_grading_keeps_partial_credit_and_rejects_booleans():
    gold = {"expected_status": "answered"}
    prediction = {"status": "answered"}
    partial = judge_qa_answer("?", gold, prediction, lambda *a, **kw: '{"score":0.5}')
    invalid = judge_qa_answer("?", gold, prediction, lambda *a, **kw: '{"score":true}')

    assert partial["answer_score"] == 0.5
    assert invalid["answer_score"] is None
    assert summarize_qa_judgments([partial, invalid, {"answer_score": 1}]) == {
        "qa_answer_score_judge": 0.5, "qa_answer_full_credit_rate": 0.333, "qa_judge_failures": 1,
    }
    assert judge_qa_answer("?", gold, {"status": "insufficient_evidence"})["answer_score"] == 0


def test_ordinal_parsing_grading_uses_partial_credit_in_f1():
    gold = {"event_type": "a"}
    pred = {"event_type": "b"}
    verdict = judge_parsing_record(
        gold, pred, lambda *a, **kw: '{"verdicts":{"event_type":{"value_score":0.5,"evidence_score":1}}}',
    )
    assert verdict["field_verdicts"]["event_type"] == 0
    assert verdict["field_verdicts_value"]["event_type"] == 0.5
    assert field_f1_from_judge([verdict["field_verdicts_value"]], [gold], [pred])[1] == 0.5

    pred["evidence"] = [{"field_paths": ["/event_type"], "chunk": {"text": "b"}}]
    supported = judge_parsing_record(
        gold, pred, lambda *a, **kw: '{"verdicts":{"event_type":{"value_score":0.5,"evidence_score":1}}}',
    )
    assert supported["field_verdicts"]["event_type"] == 0.5


def test_align_observations_matches_by_facility():
    gold = {"observations": [
        {"facility": "ПС 500 кВ Заря"},
        {"facility": "ТЭЦ-2 Тайга"},
    ]}
    pred = {"observations": [
        {"facility": "подстанция (ПС) 500 кВ Заря"},
        {"facility": "Тайга ТЭЦ"},
    ]}
    assert _align_observations(gold, pred) == [(0, 0), (1, 1)]


def test_field_f1_metrics_scores_all_observations():
    gold = {"event_type": "short_circuit", "observations": [
        {"facility": "ПС 500 кВ Заря", "event_summary": "КЗ на Заре"},
        {"facility": "ПС 220 кВ Тайга", "event_summary": "КЗ на Тайге"},
    ]}
    pred = {"event_type": "short_circuit", "observations": [
        {"facility": "ПС 500 кВ Заря", "event_summary": "КЗ на Заре"},
    ]}

    per_field, macro = field_f1_metrics([gold], [pred])
    assert per_field["observations/0/facility"]["f1"] == 1.0
    # the missed substation is scored as a miss on every one of its fields
    assert per_field["observations/1/facility"]["f1"] == 0.0
    assert per_field["observations/1/event_summary"]["f1"] == 0.0
    assert macro < 1.0


def test_field_f1_metrics_aligns_observations_by_facility_not_order():
    gold = {"observations": [
        {"facility": "ПС 500 кВ Заря", "event_summary": "КЗ на Заре"},
        {"facility": "ПС 220 кВ Тайга", "event_summary": "КЗ на Тайге"},
    ]}
    pred = {"observations": [
        {"facility": "ПС 220 кВ Тайга", "event_summary": "КЗ на Тайге"},
        {"facility": "ПС 500 кВ Заря", "event_summary": "КЗ на Заре"},
    ]}

    per_field, _ = field_f1_metrics([gold], [pred])
    assert per_field["observations/0/facility"]["f1"] == 1.0
    assert per_field["observations/1/facility"]["f1"] == 1.0
    assert per_field["observations/1/event_summary"]["f1"] == 1.0


def test_field_f1_metrics_counts_extra_observation_as_false_positive():
    gold = {"observations": [{"facility": "ПС 500 кВ Заря", "event_summary": "КЗ на Заре"}]}
    pred = {"observations": [
        {"facility": "ПС 500 кВ Заря", "event_summary": "КЗ на Заре"},
        {"facility": "ПС 110 кВ Восток", "event_summary": "КЗ на Востоке"},
    ]}

    per_field, macro = field_f1_metrics([gold], [pred])
    assert per_field["observations/0/facility"]["f1"] == 1.0
    assert per_field["observations/1/facility"]["precision"] == 0.0
    assert per_field["observations/1/event_summary"]["f1"] == 0.0


def test_single_observation_keeps_legacy_field_paths():
    gold = {"event_type": "short_circuit",
            "observations": [{"facility": "ПС 500 кВ Заря", "event_summary": "КЗ на Заре"}]}
    pred = {"event_type": "short_circuit",
            "observations": [{"facility": "ПС 500 кВ Заря", "event_summary": "КЗ на Заре"}]}

    per_field, _ = field_f1_metrics([gold], [pred])
    assert set(per_field) == {
        "report_stage", "occurred_at", "event_type",
        "fault.description", "fault.faulted_phases", "fault.ground_involved",
        "observations/0/facility", "observations/0/voltage_levels_kv",
        "observations/0/connections", "observations/0/pre_event_scheme",
        "observations/0/switching_actions", "observations/0/rpa_operations",
        "observations/0/reclosing_result", "observations/0/event_summary",
        "observations/0/rpa_assessment", "observations/0/reported_causes",
        "observations/0/recommendations",
    }
    assert per_field["observations/0/facility"]["f1"] == 1.0


def test_judge_parsing_record_scores_missing_observation_as_zero():
    gold = {"event_type": "short_circuit", "observations": [
        {"facility": "ПС 500 кВ Заря", "event_summary": "КЗ на Заре"},
        {"facility": "ПС 220 кВ Тайга", "event_summary": "КЗ на Тайге"},
    ]}
    pred = {"event_type": "short_circuit", "observations": [
        {"facility": "ПС 500 кВ Заря", "event_summary": "КЗ на Заре"},
    ]}

    verdict = judge_parsing_record(gold, pred, lambda *a, **kw: '{"verdicts":{}}')
    assert verdict["field_verdicts"]["observations/0/facility"] == 0
    assert verdict["field_verdicts"]["observations/1/facility"] == 0
    assert verdict["field_verdicts"]["observations/1/event_summary"] == 0
