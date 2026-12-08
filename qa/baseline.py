from llm import DEFAULT_MODEL, complete
from qa import build_response
from qa.prompts import V1_SYSTEM, qa_user_prompt
from qa.retrieve import records_context, search_documents


def answer(question: str, index, records_by_id: dict, top_k: int = 5, source_id: str = "qa") -> dict:
    ids = [doc_id for doc_id, _ in search_documents(index, question, top_k)]
    ctx = records_context(records_by_id, ids)

    raw = complete(V1_SYSTEM, qa_user_prompt(question, ctx), source_id=source_id,
                   system_version="qa.baseline", model=DEFAULT_MODEL)
    return build_response(raw)
