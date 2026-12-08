import os
import re
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass, asdict

import docx
from docx.document import Document as DocxDocument
from docx.oxml.ns import qn
from docx.table import Table
from docx.text.paragraph import Paragraph

from guardrails import sanitize_chunks


@dataclass
class DocumentChunk:
    source_file_id: str
    section: str
    page: int | None
    text: str

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "DocumentChunk":
        return cls(d["source_file_id"], d["section"], d.get("page"), d["text"])


def _is_heading(para: Paragraph, text: str) -> bool:
    if not text:
        return False
    if len(text) > 120:
        return False
    return any(r.bold for r in para.runs)


def _blocks(doc: DocxDocument):
    for child in doc.element.body.iterchildren():
        if child.tag == qn("w:p"):
            yield Paragraph(child, doc)
        elif child.tag == qn("w:tbl"):
            yield Table(child, doc)


def _page_parts(element) -> list[str]:
    parts = [[]]
    last_break = None

    for node in element.iter():
        if node.tag == qn("w:t"):
            text = node.text or ""
            parts[-1].append(text)
            if text.strip():
                last_break = None
        elif node.tag == qn("w:tab"):
            parts[-1].append("\t")
        elif node.tag == qn("w:noBreakHyphen"):
            parts[-1].append("-")
        elif node.tag in (qn("w:br"), qn("w:cr"), qn("w:lastRenderedPageBreak")):
            kind = node.get(qn("w:type"))
            if kind == "page" or node.tag == qn("w:lastRenderedPageBreak"):
                current = "explicit" if kind == "page" else "rendered"
                if last_break is None or last_break == current:
                    parts.append([])
                    last_break = current
                else:
                    last_break = None
            elif kind in (None, "textWrapping"):
                parts[-1].append("\n")
    return ["".join(part).strip() for part in parts]


def _dedupe_cells(cells: list[str]) -> list[str]:
    out: list[str] = []

    for c in cells:
        if not out or c != out[-1]:
            out.append(c)
    return out


def _table_rows(table: Table) -> list[tuple[str | None, str]]:
    rows = [_dedupe_cells([c.text.strip() for c in r.cells]) for r in table.rows]
    rows = [r for r in rows if any(r)]

    if not rows:
        return []

    for i, cells in enumerate(rows):
        if "раздел" in " ".join(cells).lower() or "описание" in " ".join(cells).lower():
            return _table_rows_with_header(rows, i)
    return _table_rows_fallback(rows)


def _table_rows_with_header(rows: list[list[str]], header_idx: int) -> list[tuple[str | None, str]]:
    header = rows[header_idx]
    lowered = [c.lower() for c in header]

    def col(name: str) -> int | None:
        for j, h in enumerate(lowered):
            if name in h:
                return j
        return None

    col_razdel = col("раздел")
    col_opis = col("описание")
    out: list[tuple[str | None, str]] = []

    for cells in rows[header_idx + 1:]:
        if not any(cells):
            continue
        label = cells[col_razdel] if (col_razdel is not None and col_razdel < len(cells) and cells[col_razdel]) else None
        if col_opis is not None and col_opis < len(cells):
            content = "\n".join(c for c in cells[col_opis:] if c)
        else:
            content = " ".join(c for c in cells if c)
        if not content:
            # All description cells are empty; keep the row label visible.
            content = " ".join(c for c in cells if c)
        if content:
            out.append((label, content))
    return out


def _table_rows_fallback(rows: list[list[str]]) -> list[tuple[str | None, str]]:
    out: list[tuple[str | None, str]] = []

    for cells in rows:
        if not any(cells):
            continue
        if len(cells) >= 2 and cells[0] and len(cells[0]) <= 60:
            out.append((cells[0], " ".join(c for c in cells[1:] if c)))
        else:
            out.append((None, " ".join(c for c in cells if c)))
    return out


class _ChunkBuilder:
    """Accumulates document chunks while walking blocks, tracking sections and pages."""

    def __init__(self, source_file_id: str, legacy: bool, split_pages: bool):
        self.source_file_id = source_file_id
        self.legacy = legacy
        self.split_pages = split_pages
        self.page_break_re = re.compile(r'w:br[^>]*w:type="page"')
        self.chunks: list[tuple[str, int | None, str]] = []
        self.current_section: str | None = None
        self.page = 1
        self.total_breaks = 0
        self.table_spans_pages = False
        self.buffer: list[str] = []

    @property
    def has_pending(self) -> bool:
        return bool(self.buffer or self.chunks)

    def flush(self) -> None:
        text = "\n".join(x for x in self.buffer if x.strip()).strip()
        self.buffer = []

        if text:
            page = None if self.table_spans_pages else self.page
            self.chunks.append((self.current_section or "document", page, text))

    def new_section(self, label: str) -> None:
        self.flush()
        self.current_section = label
        self.buffer.append(label)  # keep the heading text inside its own section

    def page_break(self) -> None:
        self.flush()
        self.page += 1
        self.total_breaks += 1

    def add_breaks(self, breaks: int) -> None:
        self.page += breaks
        self.total_breaks += breaks

    def count_block_breaks(self, block) -> None:
        # Keep the original chapter boundaries and page labels for the comparison systems.
        xml = block._element.xml
        self.add_breaks(xml.count("lastRenderedPageBreak") + len(self.page_break_re.findall(xml)))

    def add_paragraph(self, block: Paragraph) -> None:
        text = block.text.strip()
        parts = _page_parts(block._p) if self.split_pages else [text]

        if self.split_pages and block.paragraph_format.page_break_before and self.has_pending and (
            parts[0] or len(parts) == 1
        ):
            self.page_break()

        heading = _is_heading(block, text)

        for position, text in enumerate(parts):
            if position:
                self.page_break()
            if text and heading:
                self.new_section(text)
                heading = False
            elif text:
                self.buffer.append(text)

    def add_table(self, block: Table) -> None:
        breaks = len(_page_parts(block._tbl)) - 1 if self.split_pages else 0

        if breaks:
            self.flush()
            # The table reader reconstructs rows by section; their exact pages can be ambiguous.
            self.table_spans_pages = True

        for label, content in _table_rows(block):
            if label:
                self.new_section(label)
            if content:
                self.buffer.append(content)

        if breaks:
            self.flush()
            self.table_spans_pages = False
            self.add_breaks(breaks)

    def result(self) -> list[DocumentChunk]:
        out: list[DocumentChunk] = []

        for section, page, text in self.chunks:
            if self.total_breaks == 0 and self.legacy:
                page = None  # no reliable pagination for a legacy .doc
            out.append(DocumentChunk(self.source_file_id, section, page, text))
        return out


def chunk_document(doc: DocxDocument, source_file_id: str, legacy: bool = False, *,
                   split_pages: bool = False) -> list[DocumentChunk]:
    builder = _ChunkBuilder(source_file_id, legacy, split_pages)

    for block in _blocks(doc):
        if not split_pages:
            builder.count_block_breaks(block)
        if isinstance(block, Paragraph):
            builder.add_paragraph(block)
        else:
            builder.add_table(block)

    builder.flush()
    return builder.result()


def _find_soffice() -> str | None:
    soffice_candidates = (
        r"C:\Program Files\LibreOffice\program\soffice.exe",
        r"C:\Program Files (x86)\LibreOffice\program\soffice.exe",
        "/Applications/LibreOffice.app/Contents/MacOS/soffice",
    )
    env = os.getenv("SOFFICE")

    if env and os.path.exists(env):
        return env

    found = shutil.which("soffice") or shutil.which("libreoffice")

    if found:
        return found
    return next((p for p in soffice_candidates if os.path.exists(p)), None)


def _file_uri(path: str) -> str:
    return "file:///" + os.path.abspath(path).replace("\\", "/")


def _convert_doc_to_docx(path: str, out_dir: str) -> str:
    stem = os.path.splitext(os.path.basename(path))[0]
    out_path = os.path.join(out_dir, stem + ".docx")

    soffice = _find_soffice()

    if soffice:
        last = "no output"
        for attempt in range(3):
            started = time.time()
            with tempfile.TemporaryDirectory(prefix="lo_profile_") as profile:
                cmd = [soffice, f"-env:UserInstallation={_file_uri(profile)}",
                       "--headless", "--norestore", "--convert-to", "docx",
                       "--outdir", out_dir, path]
                result = subprocess.run(cmd, capture_output=True)
            written = os.path.exists(out_path) and os.path.getmtime(out_path) >= started - 1
            if result.returncode == 0 and written:
                return out_path

            detail = (result.stderr or result.stdout or b"").decode("utf-8", "replace").strip()
            last = detail or f"exit {result.returncode}"
            if written:
                return out_path

            time.sleep(1.0 + attempt)
        raise RuntimeError(f"LibreOffice failed to convert {os.path.basename(path)}: {last}")

    textutil = shutil.which("textutil")

    if textutil:
        subprocess.run([textutil, "-convert", "docx", "-output", out_path, path],
                       check=True, capture_output=True)
        return out_path

    if os.name == "nt":
        script = os.path.abspath(os.path.join(os.path.dirname(__file__), "utils", "convert_word.ps1"))
        subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "RemoteSigned",
                        "-File", script,
                        os.path.abspath(path), os.path.abspath(out_path)], check=True, timeout=90)
        return out_path

    raise RuntimeError(
        "Cannot convert .doc: neither LibreOffice (soffice) nor textutil is available. "
        "Install LibreOffice or run on macOS."
    )


def extract_document(path: str, source_file_id: str | None = None, work_dir: str | None = None, *,
                     split_pages: bool = False) -> list[DocumentChunk]:
    source_file_id = source_file_id or os.path.basename(path)
    ext = os.path.splitext(path)[1].lower()
    legacy = ext == ".doc"

    if ext == ".docx":
        doc = docx.Document(path)
    elif legacy:
        if work_dir is None:
            with tempfile.TemporaryDirectory(prefix="incident_doc_") as directory:
                return extract_document(path, source_file_id, directory, split_pages=split_pages)
        os.makedirs(work_dir, exist_ok=True)
        converted = _convert_doc_to_docx(path, work_dir)
        doc = docx.Document(converted)
    else:
        raise ValueError(f"Unsupported file type: {ext} (expected .doc or .docx)")

    return chunk_document(doc, source_file_id, legacy=legacy, split_pages=split_pages)


def prepare_chunks(chunks: list[DocumentChunk], guard: bool = True) -> tuple[list[DocumentChunk], list[dict]]:
    if not guard:
        return list(chunks), []
    clean, hits = sanitize_chunks([c.to_dict() for c in chunks])
    return [DocumentChunk.from_dict(d) for d in clean], hits
