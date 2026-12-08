from llm import DEFAULT_MODEL, complete
from parsing import _UNPARSED_WARNING, build_record_from_output
from parsing.prompts import V1_NO_JSON_PROMPT, V1_NO_JSON_VERSION, V1_SYSTEM, V1_SYSTEM_VERSION, parse_user_prompt


def predict(chunks, source_file_id: str, incident_id: str) -> dict:
    user = parse_user_prompt(source_file_id, chunks)
    raw = complete(V1_SYSTEM, user, source_id=source_file_id, trace_id=incident_id,
                   system_version=V1_SYSTEM_VERSION, model=DEFAULT_MODEL)
    record = build_record_from_output(raw, source_file_id, incident_id, escape_unescaped_whitespace=True)

    if record.get("warnings") == [_UNPARSED_WARNING]:
        retry_user = user + V1_NO_JSON_PROMPT
        raw = complete(V1_SYSTEM, retry_user, source_id=source_file_id, trace_id=incident_id,
                       system_version=V1_NO_JSON_VERSION, model=DEFAULT_MODEL, max_tokens=8192)
        record = build_record_from_output(raw, source_file_id, incident_id, escape_unescaped_whitespace=True)

    if record.get("warnings") == [_UNPARSED_WARNING]:
        raise ValueError(f"{source_file_id}: model output contained no parseable JSON")
    return record
