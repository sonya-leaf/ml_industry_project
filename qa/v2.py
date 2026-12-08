import json

from llm import DEFAULT_MODEL, complete
from qa import coerce_response
from qa.prompts import REFORMULATE_SYSTEM, REFORMULATE_VERSION, V2_SYSTEM, V2_SYSTEM_VERSION, qa_user_prompt
from qa.retrieve import BM25Index, extract_incident_ids, stem_tokenize
from tools import abbreviation_expansions, get_document_chunks, query_incidents
from utils import extract_json_object


def _expand(question: str) -> str:
    return "\n".join(f"- {tok}: {full}" for tok, full in abbreviation_expansions(question))


def _parse_queries(raw: str) -> list[str]:
    try:
        queries = json.loads(raw)
    except json.JSONDecodeError:
        queries = raw.splitlines()
    if not isinstance(queries, list):
        return []
    return [q.strip() for q in queries if isinstance(q, str) and q.strip()]


def _facts(rec: dict) -> str:
    fact_keys = ("occurred_at", "event_type", "report_stage", "fault", "observations")
    facts = {k: rec[k] for k in fact_keys if rec.get(k) not in (None, [], "")}
    return json.dumps(facts, ensure_ascii=False)


def _rank_chunks(chunks: list[dict], question: str) -> list[dict]:
    index = BM25Index(tokenizer=stem_tokenize)
    index.build((str(i), chunk.get("text", "")) for i, chunk in enumerate(chunks))
    matched = [int(i) for i, _ in index.search(question, top_k=len(chunks))]
    matched_ids = set(matched)
    return [chunks[i] for i in matched] + [chunk for i, chunk in enumerate(chunks) if i not in matched_ids]


def _evidence_context(question: str, records_by_id: dict, ids: list[str],
                      chunk_store: dict) -> tuple[str, dict]:
    parts = []
    citations = {}

    for iid in ids:
        rec = records_by_id.get(iid)
        if not rec:
            continue

        paths_by_text: dict[str, list[str]] = {}
        for ev in rec.get("evidence") or []:
            text = (ev.get("chunk") or {}).get("text")
            if text:
                paths = paths_by_text.setdefault(text, [])
                paths.extend(p for p in ev.get("field_paths") or [] if p not in paths)

        lines = [f"[{iid}]", "Facts (not a citation):", _facts(rec),
                 "Evidence objects (cite by ID):"]
        objects = []

        for chunk in _rank_chunks(get_document_chunks(iid, chunk_store), question):
            cid = f"E{len(citations) + 1}"
            evidence = {"field_paths": paths_by_text.get(chunk.get("text"), []), "chunk": chunk}
            citations[cid] = {"incident_id": iid, "evidence": evidence}
            objects.append(json.dumps({"id": cid, **evidence}, ensure_ascii=False))
        lines.extend(objects or ["(no evidence chunks)"])
        parts.append("\n".join(lines))

    return "\n\n".join(parts), citations


def _response(raw: str, citations: dict) -> dict:
    missing_evidence = "В найденных записях недостаточно подтверждённых данных для ответа."
    result = extract_json_object(raw)
    if result is None:
        result = {}

    ids = result.get("citation_ids")
    if not isinstance(ids, list):
        ids = []

    known_ids = dict.fromkeys(cid for cid in ids if isinstance(cid, str) and cid in citations)
    status = str(result.get("status", "")).strip().lower()
    answer = result.get("answer")

    if status == "answered" and isinstance(answer, str) and answer.strip() and known_ids:
        result["citations"] = [citations[cid] for cid in known_ids]
    else:
        explanation = answer if status == "insufficient_evidence" and isinstance(answer, str) and answer.strip() else (
            missing_evidence
        )
        result = {"status": "insufficient_evidence", "answer": explanation, "citations": []}
    return coerce_response(result)


def answer(question: str, index, records_by_id: dict, top_k: int = 5, source_id: str = "qa") -> dict:
    if not question.strip() or not records_by_id:
        return _response("", {})

    expansions = _expand(question)
    preprompt = f"Question: {question}\nAbbreviation expansions:\n{expansions or 'none'}"

    raw_qs = complete(REFORMULATE_SYSTEM, preprompt, source_id=source_id,
                      system_version=REFORMULATE_VERSION, model=DEFAULT_MODEL)
    # The original question is always searched. Reformulations are extra probes, and they
    # are searched deeper than top_k so a hit just outside one query's first page survives
    # the merge. query_incidents keeps each incident's best score.
    probes: list[str] = []

    for q in (question, *_parse_queries(raw_qs)):
        q = (q or "").strip()
        if q and q not in probes:
            probes.append(q)

    ranked = query_incidents(probes[:4], top_k=top_k, index=index, pool=top_k * 4)
    ids = [doc_id for doc_id, _ in ranked]

    # Iterative retrieval: the question may name specific incidents (e.g. "QA-08") that a
    # single BM25 pass can miss when their evidence text does not contain the id. Surface
    # any explicitly-named incident that is missing from the retrieved set with an extra
    # targeted search; the hybrid retriever forces an exact id lookup to the top.
    known_ids = list(records_by_id)
    wanted = [iid for iid in extract_incident_ids(question, known_ids) if iid not in ids]
    if wanted:
        extra = query_incidents(wanted, top_k=len(wanted), index=index, pool=len(wanted))
        extra_ids = [doc_id for doc_id, _ in extra]
        ids = extra_ids + [iid for iid in ids if iid not in extra_ids]

    evidence_query = " ".join((question, *(full for _, full in abbreviation_expansions(question, fuzzy=False))))
    ctx, citations = _evidence_context(evidence_query, records_by_id, ids, getattr(index, "chunk_store", {}))
    raw = complete(V2_SYSTEM, qa_user_prompt(question, ctx), source_id=source_id,
                   system_version=V2_SYSTEM_VERSION, model=DEFAULT_MODEL)
    return _response(raw, citations)