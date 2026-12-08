import re


def _body(chunk) -> str:
    num_label_re = re.compile(r"^\d+[.)]\s*")

    text = chunk.text.strip()
    heading = (chunk.section or "").strip()

    if heading and text.startswith(heading + "\n"):
        text = text[len(heading):].strip()
        # Empty form cells sometimes repeat the numbered column label.
        if re.sub(num_label_re, "", text).casefold() == heading.casefold():
            return ""
    return text


def _occurred_at(text: str) -> str | None:
    datetime_iso_re = re.compile(r"(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2})(?::(\d{2}))?")
    datetime_re = re.compile(r"(\d{1,2})\.(\d{1,2})\.(\d{4})[^\d]{0,4}?в\s*(\d{1,2}):(\d{2})(?::(\d{2}))?")

    m = datetime_iso_re.search(text) or datetime_re.search(text)

    if not m:
        return None
    if m.re is datetime_iso_re:
        return f"{m[1]}-{m[2]}-{m[3]}T{m[4]}:{m[5]}:{m[6] or '00'}"

    d, mo, y = int(m[1]), int(m[2]), int(m[3])
    return f"{y:04d}-{mo:02d}-{d:02d}T{int(m[4]):02d}:{int(m[5]):02d}:{m[6] or '00'}"


def _facility(text: str) -> str | None:
    facility_re = re.compile(
        r"\b(?i:ПС)[ \t]+(?:\d+[ \t]*(?i:кВ)[ \t]+)?"
        r"(?:«([^»\n]+)»|([А-ЯЁA-Z][\w-]*(?:[ \t]+[А-ЯЁA-Z][\w-]*)*))"
    )

    m = facility_re.search(text)

    if not m:
        return None
    return "подстанция (ПС) " + (m.group(1) or m.group(2)).strip()


def _summary(text: str) -> str | None:
    summary_hint_re = re.compile(r"отключ|сработа|АПВ|защит", re.I)

    lines = [line.strip() for line in text.splitlines() if len(line.strip()) > 60]

    if not lines:
        lines = [line.strip() for line in text.splitlines() if line.strip()]

    for line in lines:
        if summary_hint_re.search(line):
            return line
    return lines[0] if lines else None


def _fault(text: str) -> dict | None:
    fault_desc_re = re.compile(
        r"(?:произошло\s+)?(?:короткое\s+замыкан\w+|перекрыти\w+|обрыв\w+|повреждени\w+|\bпробо(?:й|я|е|ем|и|ев)\b)[^.\n]{0,120}",
        re.I,
    )
    phases_re = re.compile(r"фаз[аыи]?\s*[«\"']?\s*([ABC])|ф\.\s*[«\"']?\s*([ABC])", re.I)
    lone_phase_re = re.compile(r"\b([ABC])\b")
    ground_re = re.compile(r"на\s+землю|замыкан\w+\s+на\s+землю|земл\w+\s+замыкан", re.I)

    m = fault_desc_re.search(text)

    if not m:
        return None

    description = m.group(0).strip()
    phases = [g for g in phases_re.findall(text) for g in g if g]

    if not phases:
        phases = list({c for c in lone_phase_re.findall(text) if c in "ABC"})

    ground = bool(ground_re.search(text))
    return {"description": description, "faulted_phases": phases, "ground_involved": ground}


def _report_stage(text: str) -> str:
    primary_re = re.compile(r"первичн", re.I)
    final_clarified_re = re.compile(r"заверш|финальн|уточнённ|уточненн", re.I)
    final_re = re.compile(r"заверш|финальн", re.I)

    if primary_re.search(text):
        return "primary"
    if final_clarified_re.search(text):
        return "final" if final_re.search(text) else "clarified"
    return "unknown"


def _event_type(text: str) -> str:
    short_circuit_re = re.compile(r"короткое\s+замыкан|КЗ\b|к\.з\.", re.I)

    if short_circuit_re.search(text):
        return "short_circuit"
    return "unknown"


def _voltage_levels(text: str) -> list[int]:
    kv_re = re.compile(r"(\d{2,3})\s*кВ")
    return sorted({int(v) for v in kv_re.findall(text)}, reverse=True)


def predict(chunks, source_file_id: str, incident_id: str) -> dict:
    sources = [(chunk, body) for chunk in chunks if (body := _body(chunk))]
    text = "\n".join(body for _, body in sources)

    occurred = _occurred_at(text)
    facility = next((name for _, body in sources if (name := _facility(body))), None)
    summary = _summary(text)
    fault = _fault(text)
    stage = _report_stage(text)
    etype = _event_type(text)
    kv = _voltage_levels(text)

    obs = {
        "facility": facility,
        "voltage_levels_kv": kv,
        "connections": [],
        "pre_event_scheme": None,
        "switching_actions": [],
        "rpa_operations": [],
        "reclosing_result": "unknown",
        "event_summary": summary,
        "rpa_assessment": "not_reported",
        "reported_causes": [],
        "recommendations": [],
    }

    # Bind facts to their source before normalisation loses the original spelling.
    evidence = []
    cited = set()

    for chunk, body in sources:
        paths = []
        if occurred and _occurred_at(body) == occurred:
            paths.append("/occurred_at")
        if facility and _facility(body) == facility:
            paths.append("/observations/0/facility")
        if summary and summary in body:
            paths.append("/observations/0/event_summary")
        if fault and fault["description"] in body:
            paths.append("/fault/description")
        if etype != "unknown" and _event_type(body) == etype:
            paths.append("/event_type")
        if stage != "unknown" and _report_stage(body) == stage:
            paths.append("/report_stage")
        paths = [path for path in paths if path not in cited]
        if paths:
            cited.update(paths)
            evidence.append({"field_paths": paths, "chunk": chunk.to_dict()})

    return {
        "schema_version": "1.0",
        "incident_id": incident_id,
        "source_file_id": source_file_id,
        "report_stage": stage,
        "occurred_at": occurred,
        "event_type": etype,
        "fault": fault,
        "observations": [obs],
        "warnings": [],
        "evidence": evidence,
    }
