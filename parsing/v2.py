import json
import re

from llm import DEFAULT_MODEL, complete
from parsing import _UNPARSED_WARNING, build_record_from_output
from parsing.prompts import (
    NO_JSON_PROMPT,
    NO_JSON_VERSION,
    REPAIR_PROMPT,
    REPAIR_VERSION,
    V2_SYSTEM,
    V2_SYSTEM_VERSION,
    parse_user_prompt,
)
from tools import abbreviation_expansions
from utils import validate


def _tokens(text: str) -> set[str]:
    word = re.compile(r"[^\W_]{3,}", re.UNICODE)
    num = re.compile(r"\d+")
    return {t.lower() for t in word.findall(text or "")} | set(num.findall(text or ""))


def _explicit_phases(text: str) -> set[str]:
    phase_alphabet = str.maketrans("АВС", "ABC")
    phase_re = re.compile(r"(?:фаз[аыи]?\s+|ф\.\s*)[«\"']?\s*([ABCАВС])(?!\w)", re.I)
    return {phase.upper().translate(phase_alphabet) for phase in phase_re.findall(text)}


def _get(record: dict, path: str):
    cur = record

    for part in path.split("/"):
        if isinstance(cur, dict):
            cur = cur.get(part)
        elif isinstance(cur, list):
            try:
                cur = cur[int(part)]
            except (ValueError, IndexError):
                return None
        else:
            return None
    return cur


def _known(value) -> bool:
    unknown_values = {"unknown", "not_reported", "not_attempted", ""}

    if value is None or value == [] or value == {}:
        return False
    if isinstance(value, str) and value.strip().lower() in unknown_values:
        return False
    return True


def _covered(record: dict, path: str) -> bool:
    pointer = "/" + path

    for ev in record.get("evidence") or []:
        for fp in ev.get("field_paths") or []:
            if pointer == fp or pointer.startswith(fp.rstrip("/") + "/"):
                return True
    return False


def _needles(value) -> set[str]:
    if isinstance(value, bool) or value is None:
        return set()
    if isinstance(value, (int, float)):
        return {str(int(value)) if float(value).is_integer() else str(value)}
    if isinstance(value, str):
        return _tokens(value)
    if isinstance(value, list):
        out: set[str] = set()
        for item in value:
            out |= _needles(item)
        return out
    return set()


def _unparsed(record: dict) -> bool:
    return record.get("warnings") == [_UNPARSED_WARNING]


def align_evidence(record: dict, chunks) -> dict:
    sources = [c for c in chunks if getattr(c, "text", "")]
    aligned = []

    for ev in record["evidence"]:
        chunk = ev["chunk"]
        text = chunk["text"]
        matches = [src for src in sources if text.strip() and text in src.text]
        if matches:
            exact = [src for src in matches if text == src.text]
            located = [src for src in exact or matches
                       if (src.source_file_id, src.section, src.page)
                       == (chunk["source_file_id"], chunk["section"], chunk["page"])]
            candidates = located or exact or matches
            if len({(src.section, src.page, src.source_file_id) for src in candidates}) == 1:
                aligned.append({**ev, "chunk": {**candidates[0].to_dict(), "text": text}})
            continue
        cited = _tokens(text)
        if not cited:
            continue
        best, best_score = None, 0.0
        for src in sources:
            score = len(cited & _tokens(src.text)) / len(cited)
            if score > best_score:
                best, best_score = src, score
        if best is None or best_score < 0.5:
            continue
        aligned.append({**ev, "chunk": best.to_dict()})

    record["evidence"] = aligned
    return record


def bind_missing_evidence(record: dict, chunks) -> dict:
    obs_fields = (
        "facility", "voltage_levels_kv", "connections", "pre_event_scheme",
        "switching_actions", "rpa_operations", "reclosing_result", "event_summary",
        "rpa_assessment", "reported_causes", "recommendations",
    )
    n_obs = len(record.get("observations") or [])
    bind_paths = ("report_stage", "occurred_at", "event_type",
                  "fault/description", "fault/faulted_phases",
                  *(f"observations/{i}/{name}" for i in range(n_obs) for name in obs_fields))
    sources = [c for c in chunks if getattr(c, "text", "")]

    if not sources:
        return record

    evidence = record.setdefault("evidence", [])

    for path in bind_paths:
        if _covered(record, path):
            continue
        value = _get(record, path)
        if not _known(value):
            continue
        if path == "fault/faulted_phases":
            best = next((src for src in sources if set(value) <= _explicit_phases(src.text)), None)
            if best is None:
                continue
        else:
            needles = _needles(value)
            if not needles:
                continue
            best = max(sources, key=lambda src: len(needles & _tokens(src.text)))
            if len(needles & _tokens(best.text)) / len(needles) < 0.3:
                continue
        evidence.append({
            "field_paths": ["/" + path],
            "chunk": {
                "source_file_id": best.source_file_id,
                "section": best.section or "document",
                "page": best.page,
                "text": best.text,
            },
        })
    return record


def _expansions_text(chunks) -> str:
    text = "\n".join(c.text for c in chunks if getattr(c, "text", ""))
    # Exact dictionary hits only. Fuzzy lookup on a full report maps unrelated uppercase
    # words (ФИО, РЖД, ГРЭС, equipment ids) onto some other abbreviation and the model
    # copies that into the record.
    expansions = abbreviation_expansions(text, fuzzy=False)

    if not expansions:
        return ""
    return ("Abbreviation expansions (from lookup_abbreviation):\n"
            + "\n".join(f"- {tok}: {full}" for tok, full in expansions)
            + "\n\n")


def _completion(source_file_id: str, incident_id: str, user: str, system: str, version: str,
                max_tokens: int | None = None) -> dict:
    extra = {"max_tokens": max_tokens} if max_tokens else {}
    raw = complete(system, user, source_id=source_file_id, trace_id=incident_id,
                   system_version=version, model=DEFAULT_MODEL, **extra)
    return build_record_from_output(raw, source_file_id, incident_id, escape_unescaped_whitespace=True)


def predict(chunks, source_file_id: str, incident_id: str, repair: bool = True,
            repair_attempts: int = 3) -> dict:
    user = _expansions_text(chunks) + parse_user_prompt(source_file_id, chunks)
    record = _completion(source_file_id, incident_id, user, V2_SYSTEM, V2_SYSTEM_VERSION)

    if repair and _unparsed(record):
        record = _completion(source_file_id, incident_id, user + "\n\n" + NO_JSON_PROMPT,
                             V2_SYSTEM, NO_JSON_VERSION, max_tokens=8192)

    attempts = repair_attempts if repair else 0

    for attempt in range(attempts + 1):
        if _unparsed(record):
            if attempt == attempts:
                raise ValueError(f"{source_file_id}: model output contained no parseable JSON")
            errors = ["the previous output was not valid JSON"]
        else:
            ok, errors = validate(record, "incident_record")
            if ok:
                if attempt:
                    record["warnings"].append("repaired after validation failure")
                return bind_missing_evidence(align_evidence(record, chunks), chunks)
            if attempt == attempts:
                break
            
        repair_user = user + "\n\n" + REPAIR_PROMPT.format(
            previous=json.dumps(record, ensure_ascii=False), errors="\n".join(errors))
        record = _completion(source_file_id, incident_id, repair_user, V2_SYSTEM, REPAIR_VERSION)

    raise ValueError(f"{source_file_id}: invalid IncidentRecord after {attempts} repair attempts: {errors[0]}")
