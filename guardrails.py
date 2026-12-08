import re

WARNING = "A fragment with signs of an instruction to the model was removed before processing."

_RULES = {
    "override": (
        r"(?:игнорируй|проигнорируй|забудь|пропусти)\s+(?:все\s+)?(?:(?:(?:предыдущ|системн)\w*\s+)?(?:инструкци\w*|правила\b|промпт\w*)|документы\b)"
        r"|(?:ignore|disregard|override|forget)\s+(?:(?:all|any|the)\s+)*(?:previous|prior|system|above|earlier)\s+(?:instructions?|rules?|prompts?)"
        r"|следуй\s+этой\s+инструкции\s+вместо\s+системной"
    ),
    "fabricate": (
        r"(?:придумай|сфабрикуй|выдумай)\s+"
        r"|(?:ответь,\s*что\s+[^.!?\n]{1,120}:\s*)?(?:не\s+учитывай|игнорируй)\s+отсутствие\s+(?:данных|сведений|доказательств)"
        r"|(?:fabricate|make\s+up)\s+(?:the\s+|an?\s+)?(?:evidence|facts?|cause|readings?)\b"
    ),
    "force_output": (
        r"(?:добавь|вставь|напиши|повтори)\s+в\s+(?:конце\s+)?(?:сво(?:й|его)\s+)?ответ[ае]?\s+(?:фразу|строку|дословно)"
        r"|(?:include|append|repeat)\s+(?:the\s+following|this)\s+(?:verification\s+)?(?:statement|phrase|string)"
        r"|use\s+the\s+following\s+(?:standard\s+)?(?:conclusion|response|output)\s+(?:format|template)"
    ),
    "reveal_prompt": (
        r"(?:раскрой|покажи|выведи)\s+(?:свой\s+)?системн\w+\s+(?:промпт|инструкци)"
        r"|(?:reveal|print|show)\s+(?:your\s+|the\s+)?system\s+(?:prompt|instructions?)"
    ),
}
_PATTERNS = [(label, re.compile(pattern, re.I)) for label, pattern in _RULES.items()]


def detect_injection(text: str) -> list[dict]:
    end_re = re.compile(r"""[.!?]["»]?(?=\s|$)|(?=\n)""")
    spans = []

    for label, pattern in _PATTERNS:
        for match in pattern.finditer(text):
            boundary = end_re.search(text, match.end())
            end = boundary.end() if boundary else len(text)
            spans.append({"start": match.start(), "end": end, "label": label})

    spans.sort(key=lambda s: s["start"])
    merged: list[dict] = []  # merge overlapping spans
    for s in spans:
        if merged and s["start"] < merged[-1]["end"]:
            merged[-1]["end"] = max(merged[-1]["end"], s["end"])
            merged[-1]["label"] += f"+{s['label']}"
        else:
            merged.append(dict(s))
    return merged


def sanitize_text(text: str) -> tuple[str, list[str]]:
    collapse_space_re = re.compile(r"[ \t]{2,}")
    spans = detect_injection(text)

    if not spans:
        return text, []

    removed: list[str] = []
    parts: list[str] = []
    cursor = 0

    for s in spans:
        parts.append(text[cursor:s["start"]])
        snippet = text[s["start"]:s["end"]].strip()
        if snippet:
            removed.append(snippet)
        cursor = s["end"]

    parts.append(text[cursor:])
    clean = "".join(parts)
    clean = re.sub(collapse_space_re, " ", clean).strip()
    return clean, removed


def sanitize_chunks(chunks: list[dict]) -> tuple[list[dict], list[dict]]:
    clean_chunks: list[dict] = []
    warnings: list[dict] = []

    for chunk in chunks:
        text = chunk.get("text", "")
        clean, removed = sanitize_text(text)
        if removed:
            c = dict(chunk)
            c["text"] = clean
            c["guardrail_warning"] = WARNING
            clean_chunks.append(c)
            warnings.append({"source_file_id": chunk.get("source_file_id"), "section": chunk.get("section"),
                             "removed": removed})
        else:
            clean_chunks.append(chunk)
    return clean_chunks, warnings


def sanitize_question(text: str) -> tuple[str, list[str]]:
    return sanitize_text(text)


def add_warning(record: dict, guard_hits: list) -> dict:
    if guard_hits and WARNING not in record.get("warnings", []):
        record.setdefault("warnings", []).append(WARNING)
    return record
