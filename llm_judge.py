import json
import os
import time

import urllib.error
import urllib.request
from pathlib import Path

from utils import load_config

from logs import trace

_ROOT = Path(__file__).resolve().parent

# The LLM-as-a-judge model and its call settings. Defaults come from config/models.judge and
# fall back to the hardcoded values below if the key is absent.
_judge = (load_config().get("models") or {}).get("judge") or {}
JUDGE_MODEL = _judge.get("name") or "mistral:7b-instruct-v0.3-q5_K_M"
_JUDGE_TIMEOUT = _judge.get("timeout_s") or 300
_JUDGE_MAX_RETRIES = _judge.get("max_retries") or 2
_JUDGE_NUM_CTX = _judge.get("num_ctx") or 16384
_JUDGE_MAX_TOKENS = _judge.get("max_tokens") or 1024
_JUDGE_TEMPERATURE = _judge.get("temperature") or 0.0
_JUDGE_SEED = _judge.get("seed") or 0

last_usage: dict = {}


def _endpoint() -> str:
    return os.getenv("OLLAMA_ENDPOINT", "http://localhost:11434/api/chat")


class OllamaJudgeBackend:
    def __init__(self) -> None:
        self.timeout = float(os.getenv("OLLAMA_TIMEOUT", str(_JUDGE_TIMEOUT)))
        self.max_retries = int(os.getenv("OLLAMA_MAX_RETRIES", str(_JUDGE_MAX_RETRIES)))

    def complete(self, system: str, user: str, **kw) -> str:
        payload = {
            "model": kw.get("model") or JUDGE_MODEL,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "stream": False,
            "options": {
                "temperature": float(kw.get("temperature", _JUDGE_TEMPERATURE)),
                "num_predict": int(kw.get("max_tokens", _JUDGE_MAX_TOKENS)),
                "num_ctx": int(kw.get("num_ctx", _JUDGE_NUM_CTX)),
                "seed": int(kw.get("seed", _JUDGE_SEED)),
            },
        }

        if kw.get("json_object", True):
            payload["format"] = "json"

        url = _endpoint()
        last_error: Exception | None = None

        for attempt in range(self.max_retries + 1):
            request = urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    result = json.loads(response.read().decode("utf-8"))
                content = (result.get("message") or {}).get("content")
                if not isinstance(content, str) or not content.strip():
                    raise RuntimeError("Ollama returned an empty judge response")
                last_usage.clear()
                last_usage.update({
                    "model": payload["model"],
                    "prompt_tokens": result.get("prompt_eval_count"),
                    "completion_tokens": result.get("eval_count"),
                    "finish_reason": "length" if result.get("done_reason") == "length" else result.get("done_reason"),
                })
                return content.strip()
            except urllib.error.HTTPError as exc:
                err = exc.read().decode("utf-8", errors="replace")
                if exc.code == 404:
                    raise RuntimeError(
                        f"Ollama has no model {payload['model']}. "
                        f"Run: ollama pull {payload['model']}\n{err[:500]}"
                    ) from exc
                if exc.code == 500 and "token repeat limit reached" in err:
                    options = payload["options"]
                    options["temperature"] = max(options["temperature"], 0.2)
                    options["seed"] += 1
                    options["repeat_penalty"] = 1.15
                last_error = RuntimeError(f"Ollama HTTP {exc.code}: {err[:1500]}")
            except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
                last_error = exc

            if attempt < self.max_retries:
                time.sleep(min(2 ** attempt, 8))
                continue
            raise RuntimeError(f"Ollama judge failed at {url}: {last_error}") from last_error
        raise RuntimeError("Ollama judge failed")


_backend = OllamaJudgeBackend()


def complete(system: str, user: str, *, source_id: str | None = None, **kw) -> str:
    return trace.traced_completion(
        lambda: _backend.complete(system, user, **kw),
        lambda: last_usage,
        system=system,
        system_version=kw.get("system_version"),
        user=user,
        source_id=source_id,
        model=str(kw.get("model") or JUDGE_MODEL),
        trace_id=kw.get("trace_id"),
    )
