import docx
from docx.enum.text import WD_BREAK

from parsing import v1
from parsing.baseline import predict
from parsing.extract import DocumentChunk, chunk_document, extract_document
from parsing.prompts import V1_SYSTEM, V2_SYSTEM
from parsing.v2 import align_evidence, bind_missing_evidence


def _make_docx(path: str) -> None:
    d = docx.Document()
    head = d.add_paragraph("Типовая справка о работе устройств РЗА")
    head.runs[0].bold = True
    d.add_paragraph("Вводный текст про подстанцию.")
    t = d.add_table(rows=2, cols=3)
    hdr = t.rows[0].cells
    hdr[0].text = "№"
    hdr[1].text = "Раздел"
    hdr[2].text = "Описание"
    row = t.rows[1].cells
    row[0].text = "1."
    row[1].text = "Присоединение"
    row[2].text = "КВЛ 500 кВ Заря"
    d.add_paragraph("Заключительный абзац.")
    d.save(path)


def test_extract_sections_and_table(tmp_path):
    p = str(tmp_path / "rep.docx")
    _make_docx(p)
    chunks = extract_document(p)
    texts = {c.section: c.text for c in chunks}

    # bold heading becomes a section whose text includes the heading
    assert "Типовая справка о работе устройств РЗА" in texts
    assert "Вводный текст про подстанцию." in texts["Типовая справка о работе устройств РЗА"]

    # table "Раздел"/"Описание" row becomes its own section
    assert "Присоединение" in texts
    assert "КВЛ 500 кВ Заря" in texts["Присоединение"]

    # trailing paragraph belongs to the last section
    assert any("Заключительный абзац." in v for v in texts.values())

    # page is set (docx with no page breaks -> page 1)
    for c in chunks:
        assert c.page == 1
        assert c.source_file_id == "rep.docx"
        assert c.section
        assert c.text


def test_table_with_multiple_description_columns_keeps_all_substations(tmp_path):
    d = docx.Document()
    d.add_paragraph("Справка РЗА.")
    t = d.add_table(rows=4, cols=4)
    t.rows[0].cells[0].text = "№"
    t.rows[0].cells[1].text = "Раздел"
    t.rows[0].cells[2].text = "Описание"
    t.rows[0].cells[3].text = "Описание"
    t.rows[1].cells[0].text = "1."
    t.rows[1].cells[1].text = "Присоединение"
    t.rows[1].cells[2].text = "ВЛ 220 кВ Луч – Восток"
    t.rows[1].cells[3].text = "ВЛ 220 кВ Луч – Восток"
    t.rows[2].cells[0].text = "2."
    t.rows[2].cells[1].text = "Описание схемы ПС на момент ТН"
    t.rows[2].cells[2].text = "Схема ПС 330 кВ Луч нормальная."
    t.rows[2].cells[3].text = "Схема ПС 220 кВ Восток нормальная."
    t.rows[3].cells[0].text = "3."
    t.rows[3].cells[1].text = "Раздел"
    t.rows[3].cells[2].text = "ПС 330 кВ Луч"
    t.rows[3].cells[3].text = "ПС 220 кВ Восток"
    p = str(tmp_path / "two_col.docx")
    d.save(p)

    chunks = extract_document(p)
    texts = {c.section: c.text for c in chunks}
    assert "ПС 330 кВ Луч" in texts["Раздел"] and "ПС 220 кВ Восток" in texts["Раздел"]
    assert "Схема ПС 330 кВ Луч нормальная." in texts["Описание схемы ПС на момент ТН"]
    assert "Схема ПС 220 кВ Восток нормальная." in texts["Описание схемы ПС на момент ТН"]


def test_v1_prompt_does_not_expand_abbreviations():
    assert "Do not expand them" in V1_SYSTEM
    assert "lookup_abbreviation" in V2_SYSTEM


def test_v1_retries_incomplete_json_and_keeps_a_valid_first_response(monkeypatch):
    chunks = [DocumentChunk("report.docx", "Событие", 1, "Отключился насос охлаждения.")]
    complete_record = ('{"event_type":"other","report_stage":"unknown","occurred_at":null,'
                       '"fault":null,"observations":[],"evidence":[],"warnings":[]}')
    outputs = iter(('{"event_type":"other"', complete_record, complete_record))
    calls = []

    def complete(_system, _user, **kwargs):
        calls.append(kwargs)
        return next(outputs)

    monkeypatch.setattr(v1, "complete", complete)
    record = v1.predict(chunks, "report.docx", "INC-1")
    assert record["event_type"] == "other"
    assert record["incident_id"] == "INC-1"
    assert [call.get("max_tokens") for call in calls] == [None, 8192]

    v1.predict(chunks, "report.docx", "INC-2")
    assert len(calls) == 3


def test_bind_missing_evidence_cites_the_chunk_that_contains_the_value():
    chunk = DocumentChunk("10.docx", "Оборудование", 1, "АТ-2 500 кВ, сторона 220 кВ и 35 кВ.")
    other = DocumentChunk("10.docx", "Прочее", 1, "Погода на объекте была ясной весь день.")
    record = {"observations": [{"voltage_levels_kv": [500, 220, 35], "facility": None}], "evidence": []}
    bind_missing_evidence(record, [other, chunk])
    paths = [ev["field_paths"] for ev in record["evidence"]]
    assert ["/observations/0/voltage_levels_kv"] in paths
    cited = record["evidence"][0]["chunk"]["text"]
    assert "500" in cited and "220" in cited


def test_nested_fault_paths_use_the_original_text():
    chunk = DocumentChunk("10.docx", "Оборудование", 1, "Короткое замыкание. фаза А, фаза a.")
    record = {"fault": {"description": "Короткое замыкание", "faulted_phases": ["A"]}, "evidence": []}
    bind_missing_evidence(record, [chunk])
    evidence = {path: e["chunk"] for e in record["evidence"] for path in e["field_paths"]}
    assert evidence["/fault/description"] == evidence["/fault/faulted_phases"] == chunk.to_dict()


def test_page_breaks_split_text_before_and_after_the_break():
    doc = docx.Document()
    doc.add_paragraph("Первая страница.")
    paragraph = doc.add_paragraph()
    paragraph.add_run("До разрыва.").add_break(WD_BREAK.PAGE)
    paragraph.add_run("После разрыва.")
    doc.add_paragraph("Вторая страница.")
    assert [(p.page, p.text) for p in chunk_document(doc, "sample.docx", split_pages=True)] == [
        (1, "Первая страница.\nДо разрыва."),
        (2, "После разрыва.\nВторая страница."),
    ]


def test_align_evidence_replaces_a_paraphrase_and_keeps_a_verbatim_quote():
    src = DocumentChunk("02.docx", "Описание", 1,
                        "Автоматическое повторное включение секции шин было успешным после осмотра.")
    other = DocumentChunk("02.docx", "Прочее", 1, "Совсем другой текст про погоду на объекте вчера.")
    record = {"evidence": [
        {"chunk": {"source_file_id": "x", "section": "?", "page": None,
                   "text": "повторное включение шин секции прошло успешно"}},
        {"chunk": {"source_file_id": "02.docx", "section": "Описание", "page": 1,
                   "text": "было успешным"}},
    ]}
    align_evidence(record, [other, src])
    assert record["evidence"][0]["chunk"]["text"] == src.text
    assert record["evidence"][0]["chunk"]["section"] == "Описание"
    assert record["evidence"][1]["chunk"]["text"] == "было успешным"


def test_baseline_cites_original_chunks_for_normalised_fields():
    chunks = [
        DocumentChunk("report", "Описание схемы ПС на момент ТН", 1,
                      "Описание схемы ПС на момент ТН\n4. Описание схемы ПС на момент ТН"),
        DocumentChunk("report", "на ПС 110 кВ Луч.", 1, "на ПС 110 кВ Луч."),
        DocumentChunk("report", "Время", 1, "Время\n12.03.2024 в 05:15"),
        DocumentChunk("report", "Событие", 2, "Событие\nПроизошло короткое замыкание на линии."),
    ]
    record = predict(chunks, "report", "INC-1")
    sources = {p: e["chunk"] for e in record["evidence"] for p in e["field_paths"]}
    assert record["observations"][0]["facility"] == "подстанция (ПС) Луч"
    assert sources["/observations/0/facility"] == chunks[1].to_dict()
    assert sources["/occurred_at"] == chunks[2].to_dict()
    assert sources["/fault/description"] == chunks[3].to_dict()
