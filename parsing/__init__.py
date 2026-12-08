from utils import extract_json_object, require_valid

_UNPARSED_WARNING = "model output contained no parseable JSON"


def build_record_from_output(raw: str, source_file_id: str, incident_id: str, *,
                             escape_unescaped_whitespace: bool = False) -> dict:
    obj = extract_json_object(raw, escape_unescaped_whitespace=escape_unescaped_whitespace)

    if obj is None:
        return {
            "schema_version": "1.0",
            "incident_id": incident_id,
            "source_file_id": source_file_id,
            "report_stage": "unknown",
            "occurred_at": None,
            "event_type": "unknown",
            "fault": None,
            "observations": [],
            "warnings": [_UNPARSED_WARNING],
            "evidence": [],
        }

    obj["schema_version"] = "1.0"
    obj["incident_id"] = incident_id
    obj["source_file_id"] = source_file_id
    return obj


_SYSTEMS = None


def parse(system: str, chunks, source_file_id: str, incident_id: str) -> dict:
    global _SYSTEMS
    if _SYSTEMS is None:
        from parsing import baseline, v1, v2
        _SYSTEMS = {
            "baseline": baseline.predict,
            "v1": v1.predict,
            "v2": v2.predict,
        }
    return require_valid(_SYSTEMS[system](chunks, source_file_id, incident_id), "incident_record")
