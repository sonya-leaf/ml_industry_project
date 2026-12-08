from utils import extract_json_object, require_valid


def build_response(raw: str) -> dict:
    return coerce_response(extract_json_object(raw))


def coerce_response(obj: dict | None) -> dict:
    obj = obj or {}
    status = str(obj.get("status") or "").strip().lower()
    answer = obj.get("answer") if isinstance(obj.get("answer"), str) else ""
    citations = [c for c in obj.get("citations", [])
                 if isinstance(c, dict) and isinstance(c.get("incident_id"), str) and c.get("incident_id")]

    if status == "insufficient_evidence" or not answer.strip():
        return {"schema_version": "1.0", "status": "insufficient_evidence", "answer": answer, "citations": []}
    return {"schema_version": "1.0", "status": "answered", "answer": answer, "citations": citations}


def answer(system: str, question: str, index, records_by_id: dict, top_k: int = 5, source_id: str = "qa") -> dict:
    global _SYSTEMS
    if _SYSTEMS is None:
        from qa import baseline, v1, v2
        _SYSTEMS = {
            "baseline": baseline.answer,
            "v1": v1.answer,
            "v2": v2.answer,
        }
    response = _SYSTEMS[system](question, index, records_by_id, top_k=top_k, source_id=source_id)
    return require_valid(response, "qa_response")


_SYSTEMS = None
