import glob
import json
import logging
import os
import re
import time
from collections import Counter, defaultdict

from utils import load_config, repo_path

RUN_ID = os.getenv("PGIA_RUN_ID") or time.strftime("%Y%m%d_%H%M%S")
RUN_DATE = time.strftime("%Y%m%d")
_PRICING: dict | None = None


def _pricing() -> dict:
    global _PRICING
    if _PRICING is None:
        models = (load_config().get("models") or {}).values()
        _PRICING = {
            m["name"]: {"per_1m_in": m.get("per_1m_in", 0.0), "per_1m_out": m.get("per_1m_out", 0.0)}
            for m in models if isinstance(m, dict) and m.get("name")
        }
    return _PRICING


def _cost(model: str, prompt_tokens: int | None, completion_tokens: int | None) -> float:
    price = _pricing().get(model)
    if not price:
        return 0.0
    per_in = float(price.get("per_1m_in", 0.0))
    per_out = float(price.get("per_1m_out", 0.0))
    return (prompt_tokens or 0) / 1e6 * per_in + (completion_tokens or 0) / 1e6 * per_out


def _traces_root() -> str:
    return repo_path("out", "traces")


def _task(system_version) -> str:
    tasks = {"parsing", "qa", "judge"}
    prefix = str(system_version or "").split(".", 1)[0]
    return prefix if prefix in tasks else "other"


def _file_name(item_id) -> str:
    unsafe_re = re.compile(r"[^\w.\-]+")
    name = unsafe_re.sub("_", str(item_id or "")).strip("._")
    return f"{RUN_DATE}_{name or 'unknown'}.jsonl"


def log_call(*, system: str, system_version, user: str, output: str | None, source_id: str | None,
             model: str, latency_s: float, publishable: bool = False,
             trace_id: str | None = None,
             prompt_tokens: int | None = None, completion_tokens: int | None = None,
             error_type: str | None = None) -> None:
    task = _task(system_version)
    entry = {
        "ts": time.time(),
        "run_id": RUN_ID,
        "task": task,
        "model": model,
        "system_version": system_version,
        "source_id": source_id,
        "trace_id": trace_id,
        "publishable": publishable,
        "status": "error" if error_type else "success",
        "error_type": error_type,
        "latency_s": latency_s,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "cost_usd": None if error_type else round(_cost(model, prompt_tokens, completion_tokens), 6),
        "prompt_len_chars": len(system) + len(user),
        "output_len_chars": len(output or ""),
        "system": system,
        "user": user,
        "output": output,
    }
    d = os.path.join(_traces_root(), task)
    os.makedirs(d, exist_ok=True)

    with open(os.path.join(d, _file_name(trace_id or source_id)), "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def traced_completion(complete, usage, *, system: str, user: str, source_id: str | None,
                      model: str, system_version: str | None, trace_id: str | None) -> str:
    started = time.monotonic()
    fields = dict(system=system, user=user, source_id=source_id, model=model,
                  system_version=system_version, trace_id=trace_id)

    try:
        output = complete()
    except (Exception, KeyboardInterrupt) as exc:
        try:
            log_call(**fields, output=None, latency_s=round(time.monotonic() - started, 3),
                     error_type=type(exc.__cause__ or exc).__name__)
        except OSError as trace_error:
            logging.getLogger(__name__).warning("Could not write failed model call trace: %s",
                                                type(trace_error).__name__)
        raise

    tokens = usage()
    log_call(**fields, output=output, latency_s=round(time.monotonic() - started, 3),
             prompt_tokens=tokens.get("prompt_tokens"), completion_tokens=tokens.get("completion_tokens"))
    return output


def report(trace_files: list[str] | None = None, run_id: str | None = None) -> dict:
    if trace_files is None:
        trace_files = sorted(glob.glob(os.path.join(_traces_root(), "**", "*.jsonl"), recursive=True))

    calls = failed = 0
    latency = in_chars = out_chars = in_tokens = out_tokens = 0
    cost = 0.0
    by_model: Counter[str] = Counter()
    by_task: Counter[str] = Counter()
    cost_by_model: dict[str, float] = defaultdict(float)

    for path in trace_files:
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    e = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if run_id and e.get("run_id") != run_id:
                    continue
                calls += 1
                failed += e.get("status") == "error"
                latency += e.get("latency_s", 0.0)
                in_chars += e.get("prompt_len_chars", 0)
                out_chars += e.get("output_len_chars", 0)
                in_tokens += e.get("prompt_tokens") or 0
                out_tokens += e.get("completion_tokens") or 0
                entry_cost = e.get("cost_usd") or 0.0
                cost += entry_cost
                model = e.get("model", "?")
                by_model[model] += 1
                cost_by_model[model] += entry_cost
                by_task[e.get("task", "?")] += 1
    
    return {
        "calls": calls,
        "successful_calls": calls - failed,
        "failed_calls": failed,
        "total_latency_s": round(latency, 2),
        "prompt_chars": in_chars,
        "output_chars": out_chars,
        "prompt_tokens": in_tokens,
        "completion_tokens": out_tokens,
        "total_cost_usd": round(cost, 6),
        "by_model": dict(by_model),
        "by_task": dict(by_task),
        "cost_by_model": {k: round(v, 6) for k, v in cost_by_model.items()},
    }
