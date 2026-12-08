import io
import json
import urllib.request

import pytest

import llm
import llm_judge
from logs import trace


@pytest.mark.parametrize("client", ["qwen", "ollama"])
def test_failed_model_call_is_traced_without_previous_token_usage(client, tmp_path, monkeypatch):
    monkeypatch.setattr(trace, "_traces_root", lambda: str(tmp_path))
    monkeypatch.setattr(llm.time, "sleep", lambda _: None)
    monkeypatch.setenv("QWEN_ENDPOINT", "http://localhost:8000")
    monkeypatch.setenv("QWEN_API_KEY", "unused")

    if client == "qwen":
        complete = llm.complete
        response = {"choices": [{"message": {"content": "ok"}}],
                    "usage": {"prompt_tokens": 7, "completion_tokens": 3}}
    else:
        complete = llm_judge.complete
        response = {"message": {"content": "ok"}, "prompt_eval_count": 7, "eval_count": 3}

    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: io.BytesIO(json.dumps(response).encode()))
    assert complete("system", "question", source_id="q1", system_version="qa.test") == "ok"

    def fail(*args, **kwargs):
        raise TimeoutError("provider details")

    monkeypatch.setattr(urllib.request, "urlopen", fail)

    with pytest.raises(RuntimeError, match="provider details"):
        complete("system", "question", source_id="q1", system_version="qa.test")

    path, = tmp_path.rglob("*.jsonl")
    success, error = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert success["status"] == "success"
    assert error["status"] == "error"
    assert error["error_type"] == "TimeoutError"
    assert "provider details" not in json.dumps(error)
    assert error["prompt_tokens"] is error["completion_tokens"] is error["cost_usd"] is error["output"] is None

    summary = trace.report([str(path)])
    assert (summary["calls"], summary["successful_calls"], summary["failed_calls"]) == (2, 1, 1)
    assert (summary["prompt_tokens"], summary["completion_tokens"]) == (7, 3)
