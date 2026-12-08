from qa import baseline, build_response, v2
from qa.retrieve import RecordingIndex, index_records
from qa.v2 import _response


def _record(incident_id, text):
    chunk = {"source_file_id": f"{incident_id}.docx", "section": "Report", "page": 1, "text": text}
    evidence = {"chunk": chunk, "field_paths": ["/observations/0/event_summary"]}
    return {"incident_id": incident_id, "evidence": [evidence]}


def test_baseline_searches_document_text_with_no_id_boost(monkeypatch):
    index, records = index_records([
        _record("INC-1", "Проведён осмотр оборудования."),
        _record("INC-2", "Обнаружена утечка теплоносителя."),
    ])

    def complete(_system, prompt, **_kwargs):
        assert "[INC-2]" in prompt
        assert "[INC-1]" not in prompt
        return '{"status":"insufficient_evidence","answer":"Данных недостаточно.","citations":[]}'

    def hybrid_search(*_args, **_kwargs):
        raise AssertionError("Baseline must bypass hybrid search")

    monkeypatch.setattr(index, "search", hybrid_search)
    monkeypatch.setattr(baseline, "complete", complete)
    recording_index = RecordingIndex(index)
    baseline.answer("Утечка теплоносителя в INC-1?", recording_index, records, top_k=1)
    assert recording_index.ranked(1) == ["INC-2"]


def test_v2_orders_evidence_and_resolves_only_known_ids(monkeypatch):
    record = _record("INC-3", "Первичный осмотр без замечаний.")
    relevant = _record("INC-3", "После ремонта насос перезапущен.")["evidence"][0]
    record["evidence"].append(relevant)
    index, records = index_records([record])

    def complete(_system, prompt, **kwargs):
        if kwargs["system_version"] == v2.REFORMULATE_VERSION:
            return '[]'
        assert prompt.index("После ремонта насос перезапущен.") < prompt.index("Первичный осмотр")
        return '{"status":"answered","answer":"Насос перезапущен.","citation_ids":["E1","E999","E1",1]}'

    monkeypatch.setattr(v2, "complete", complete)
    response = v2.answer("Что стало с насосом?", index, records)
    assert response["citations"] == [{"incident_id": "INC-3", "evidence": relevant}]


def test_v2_requires_a_citation_from_retrieval():
    raw = '{"status":"answered","answer":"Насос перезапущен.","citation_ids":["E999"]}'
    response = _response(raw, {})
    assert response["status"] == "insufficient_evidence"
    assert response["answer"]
    assert response["citations"] == []


EVIDENCE = {"field_paths": ["/observations/0/event_summary"],
            "chunk": {"source_file_id": "a.docx", "section": "s", "page": 1, "text": "текст"}}
ANSWERED = '{"schema_version":"1.0","status":"answered","answer":"да","citations":[{"incident_id":"QA-01","evidence":%s}]}'


def test_valid_passthrough():
    r = build_response(ANSWERED % str(EVIDENCE).replace("'", '"'))
    assert r["status"] == "answered"
    assert len(r["citations"]) == 1


def test_no_json_downgrades():
    r = build_response("просто текст без json")
    assert r["status"] == "insufficient_evidence"
    assert r["citations"] == []


def test_invalid_status_with_answer_is_answered():
    # an unrecognized status with a real answer must not be thrown away
    r = build_response('{"status":"maybe","answer":"x","citations":[]}')
    assert r["status"] == "answered"
    assert r["answer"] == "x"


def test_answered_without_citations_is_kept():
    r = build_response('{"schema_version":"1.0","status":"answered","answer":"да","citations":[]}')
    assert r["status"] == "answered"
    assert r["answer"] == "да"


def test_imperfect_citation_evidence_keeps_answer():
    # missing field_paths in evidence must not downgrade a good answer to insufficient_evidence
    r = build_response('{"schema_version":"1.0","status":"answered","answer":"да",'
                       '"citations":[{"incident_id":"QA-01","evidence":{"chunk":'
                       '{"source_file_id":"a","section":"s","page":1,"text":"t"}}}]}')
    assert r["status"] == "answered"
    assert r["answer"] == "да"


def test_citations_keep_incident_id():
    r = build_response('{"schema_version":"1.0","status":"answered","answer":"да",'
                       '"citations":[{"incident_id":"QA-01"},{"incident_id":"QA-02","evidence":%s}]}'
                       % str(EVIDENCE).replace("'", '"'))
    assert r["status"] == "answered"
    assert [c["incident_id"] for c in r["citations"]] == ["QA-01", "QA-02"]


def test_extra_field_is_stripped():
    # additionalProperties:false must drop unknown keys
    r = build_response('{"schema_version":"1.0","status":"insufficient_evidence","answer":"","citations":[],"extra":1}')
    assert "extra" not in r
