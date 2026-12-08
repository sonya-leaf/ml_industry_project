from llm import DEFAULT_MODEL, complete
from qa import build_response
from qa.prompts import (
    V1_SYSTEM,
    V1_SYSTEM_VERSION,
    qa_user_prompt,
)
from qa.retrieve import records_context
from tools import query_incidents


def answer(question: str, index, records_by_id: dict, top_k: int = 5, source_id: str = "qa") -> dict:
    # Hybrid retrieval (abbreviation expansion, chunk index, explicit incident-id and
    # facility lookup) so a question naming a specific document surfaces that record.
    ranked = query_incidents([question], top_k=top_k, index=index, pool=top_k * 4)
    ids = [doc_id for doc_id, _ in ranked]
    ctx = records_context(records_by_id, ids)

    raw = complete(V1_SYSTEM, qa_user_prompt(question, ctx), source_id=source_id,
                   system_version=V1_SYSTEM_VERSION, model=DEFAULT_MODEL)
    return build_response(raw)
