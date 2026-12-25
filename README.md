# Power Grid Incident Analyst

An LLM system that turns messy Russian power-grid incident reports (DOC/DOCX) into structured
records and answers free-form questions over the resulting archive with cited evidence.

**The user.** A relay-protection engineer who needs to reconstruct what happened
during an incident and why. Input is a report (-> parsing) or a question (-> QA); the output is a
structured record or an answer with citations. The decision that depends on the output is
whether the protection equipment acted correctly and what to check/fix next.

**Why an LLM.** The reports are written in free-form Russian. There is a template, but each
engineer fills it differently: the same fact ends up in different tables, and abbreviations are used
without being explained. A rules parser would only handle the variants someone thought to write
rules for, and classical ML would need labelled data we do not have. An LLM understands the text
as it is written, so it can work with the reports without either of those restrictions.

## Team contributions

- **Anna Nikiforova** — the golden set and the codebase: project structure, parsing/QA systems, data, evaluation.
- **Kseniya Zubarevich** — the models: LLM integrations, the judge, and model configuration/tuning.
- **Aleksey Evdakov** — domain consulting: reviewed the golden set and the parsing/QA results as a relay-protection expert.

## Data

### The corpus

The real incident corpus (private) holds 231 incident folders from 2024, 207 of them with
DOC/DOCX reports, provided by ПАО «Россети» grid units. The golden set below is a hand-labeled
sample drawn from it.

During parsing we split each document into chunks, and each chunk is tagged with the source
file id and the section it came from; a page number is attached where the document has
pagination markers, and left as null for legacy `.doc` files without reliable pagination.

### Golden set

The golden set (`data/golden_set/`) holds 50 labeled records + 30 QA questions:

```
data/golden_set/
  raw_docs/                     # original documents
    parsing/                    #   20 real incident reports (DOC/DOCX), 4 with prompt injection (*_inj.*)
    qa/                         #   20 QA archive reports
  parsed_docs/                  # parsed records
    parsing/                    #   20 hand-verified gold IncidentRecords
    qa/                         #   20 QA archive records
    synthetic/                  #   10 synthetic records (publishable)
  questions/                    # question sets
    qa.csv                      #   30 questions: expected status, reference answer, relevant incident ids
    synthetic.csv               #   10 synthetic questions (publishable)
  abbreviations.csv             # domain abbreviation dictionary for lookup_abbreviation
```

The private repository includes the real source documents and their evaluation artifacts.

### Synthetic set

The synthetic set (`parsed_docs/synthetic/`, 10 records + 10 questions) is built to mirror the
structure of the real reports, but with anonymized working names, so it can be shared publicly
without exposing real infrastructure data.

## Project

The project splits into two tasks. **Parsing** turns a report into a structured `IncidentRecord`;
**QA** answers a free-form question over the archive with citations. Each task is implemented
in three versions — `baseline`, `v1` and `v2` — that build on each other: each step exists
because the previous one left a measurable gap.

### Project structure

```
parsing/                       # report -> IncidentRecord
  __init__.py                  #   record builder + system dispatcher
  extract.py                   #   DOC/DOCX -> text chunks (document, section, page)
  baseline.py                  #   regex-based parser (no LLM)
  v1.py                        #   Qwen extraction, one retry on malformed JSON
  v2.py                        #   Qwen + abbreviation lookup + schema repair + evidence binding
  prompts.py                   #   all parsing prompts
  utils/convert_word.ps1       #   Windows-only .doc -> .docx helper
qa/                            # question -> QAResponse
  __init__.py                  #   response builder + system dispatcher
  retrieve.py                  #   BM25 + HybridRetriever (forced incident/facility lookup)
  baseline.py                  #   document BM25 on the raw question
  v1.py                        #   hybrid retrieval on the raw question
  v2.py                        #   reformulate + hybrid + iterative lookup + ranked evidence
  prompts.py                   #   all QA prompts
logs/                          # logging + model-call tracing
  trace.py                     #   trace writer + report()
schemas/                       # JSON schemas
  incident_record.schema.json  #   IncidentRecord schema
  qa_response.schema.json      #   QAResponse schema
config/                        # configuration
  config.yaml                  #   agent/judge models and pricing
scripts/                       # entry points
  run.py                       #   generate predictions
  eval.py                      #   score metrics
  judge.py                     #   LLM judge
  run_all.py                   #   full comparison (make compare)
  ask.py                       #   interactive QA
  demo.py                      #   end-to-end demo
  *_smoke.py                   #   offline smoke checks
tests/                         # offline tests
data/golden_set/               # raw reports, parsed gold records, questions
reports/                       # evaluation_report.md, threat_model.md, artifacts
out/                           # run artifacts: predictions, verdicts, traces, metrics
tools.py                       # read-only tools: lookup_abbreviation, query_incidents, get_document_chunks
guardrails.py                  # regex prompt-injection filter
llm.py                         # Qwen client (agent model)
llm_judge.py                   # Mistral client (judge)
evaluation.py                  # metrics + judge rubrics
utils.py                       # shared helpers (JSON extraction, paths)
Makefile                       # make targets (test, compare, reports, ...)
pyproject.toml, uv.lock        # pinned dependencies
```

### Models

- **Qwen 3.8 27B** — the agent model for parsing and QA (OpenAI-compatible endpoint).
- **Mistral 7B** — LLM-as-a-judge, run locally via Ollama.

### The systems (baseline → v1 → v2)

#### baseline

- **Parsing:** a hand-written regex parser, no LLM. It extracts a single observation per
  document, so a report covering several substations is under-parsed.
- **QA:** document-level BM25 over the archive, using the raw question.

The baseline is the "no LLM" lower bound. It shows how far pure rules and keyword search go on
this data.

#### v1

- **Parsing:** rules cannot capture the vocabulary and layout of the reports, so the LLM takes
  over extraction, filling the JSON schema directly, with one retry if the output is malformed.
- **QA:** plain BM25 cannot surface a specific incident when the question names it by id
  (e.g. "QA-08") but the id is absent from the evidence text, so v1 uses a hybrid retriever
  that fuses document and chunk scores and forces an exact lookup for any named incident or
  facility to the top.

v1 improves the numbers a lot, but it leaves two gaps. Parsing produces the right facts without
tying them to the source, and QA still retrieves poorly when the question is badly phrased and
lets the model pick evidence from anywhere.

#### v2

- **Parsing:** v2 adds an abbreviation lookup, a schema-repair step when the model overflows, 
  and evidence binding on every value.
- **QA:** v1 leaves badly-phrased questions retrieving poorly and evidence ungrounded, so v2 has
  the model reformulate the question into 1–3 diverse probes, performs iterative retrieval — if
  a named incident was missed, it issues a targeted follow-up search — and ranks the evidence
  within each retrieved record.

v2 is the final system: fields are tied to their source chunks, and every answer is grounded in
verbatim evidence from the retrieved records.

The two LLM versions are compared against the baseline. Retrieval is evaluated separately
(Recall@k) and the answers are graded by the judge.

**The tools.** The system uses three read-only tools, defined in `tools.py`.
The pipeline calls them; the model does not. Two of the tools use structured
data. Demo results and failure cases are mentioned in `reports/evaluation_report.md`.

1. `lookup_abbreviation` tool expands a domain abbreviation against `data/abbreviations.csv`.
**Inputs:** required string `query`, string `context` (default `""`), and
`top_k` (default `3`). The dictionary columns are `abbreviation`, `full_form`,
`spelling_variants` and `note`. The query and each candidate spelling are
lowercased, and a row is kept when the best RapidFuzz ratio is at least 0.4.
**Output:** a list of dictionary rows, best match first. Each row keeps the four
CSV fields and adds `score`, a match score in `[0, 1]` rounded to 3 decimals.
Parsing v2 uses exact dictionary match.

2. `query_incidents` tool ranks incidents for one or more text queries. 
**Inputs:** `queries` (a string or a list of strings), `top_k` (default `5`), 
`index` (`BM25Index` or `HybridRetriever`), and optional `pool` (per-query
search depth; defaults to `top_k`). The hybrid index used by v1 and v2 also
forces an exact incident-id or facility hit to the top of its own ranking.
`query_incidents` then keeps each incident's best score across the queries.
**Output:** a list of pairs, highest score first - `incident_id` and retrieval score.

3. `get_document_chunks` tool returns the stored source chunks of one incident. 
**Inputs:** required string `document_id` and optional `chunk_store` (map from 
incident id to chunk list). 
**Output:** a list of chunk objects with `source_file_id`, `section`, 
`page` (int or null) and verbatim `text`.

**Why a workflow, not an agent.** The QA pipeline calls these tools in a fixed order — expand
abbreviations, retrieve candidates, read the evidence — and the model reasons over the results
without executing a tool itself. The steps are fully determined by the question, so letting the
model choose tools would only add latency; a self-driving agent pays off for open-ended tasks
whose sequence is unknown in advance. And since every tool is read-only, no human approval is
needed.

## Safety

The input filter in `guardrails.py` scans source documents and user questions for prompt
injection before they reach the model. The guardrail is a deterministic regex scan, not a
second model: a separate LLM guardrail would need an extra model instance or an extra
inference per input, which is beyond our сompute budget. The scan gives the same verdict
for the same input, but complex or novel injection phrasings can slip through — the model's
own security instructions stay the last line of defence. Results from the guarded run
are summarized in the threat model report.

## LLMOps

Each model call is traced to `out/traces/<task>/`. The duration includes retries.
Successful calls include the output and reported token usage. Failed calls record the
error type, with token usage and cost marked as unavailable. The trace row stores the
full prompt and output, so a private run keeps private text under `out/`. Latency and
cost come from the trace.
The threat model describes who can read those traces, how long they are kept, and the
check before publishing.

## Quick start

### Setup

Python 3.11–3.14 and uv. For legacy `.doc` use LibreOffice, macOS `textutil`, or installed desktop Microsoft Word on Windows. The Word fallback opens the source read-only with macros disabled and converts it in a temporary directory.

```bash
uv sync --locked --extra dev
source .venv/bin/activate                          # Windows PowerShell: .\.venv\Scripts\Activate.ps1
cp .env.example .env                                # then fill in secrets
ollama pull mistral:7b-instruct-v0.3-q5_K_M         # judge model
```

`.env` (see `.env.example`):
- `QWEN_ENDPOINT`, `QWEN_API_KEY` — the Qwen agent model (required for LLM systems).
- `OLLAMA_ENDPOINT` (default `http://localhost:11434/api/chat`) — Mistral judge.
- `OLLAMA_TIMEOUT`, `OLLAMA_MAX_RETRIES` — optional.

The lockfile pins uv and transitive dependencies. Run the offline check with
`uv run --locked --extra dev pytest` (no model needed).

### Run

Every task supports `baseline`, `v1` and `v2`. LLM systems need the `.env`
endpoint set; baseline parsing runs without a model. Baseline QA uses Qwen.

#### Make targets

Activate the virtual environment and use GNU Make or Windows `nmake /f Makefile`.
The default dataset is the shareable synthetic set.

For a quick start `make compare`  to generate all the results. 

Available run commands: 
| Command | Result |
|---|---|
| `make test` | Run offline tests |
| `make safety` | Count flagged injection samples and ordinary questions |
| `make parsing SYSTEMS=baseline` | Parse and score the parsing set |
| `make qa-records SYSTEMS=baseline` | Build and score the QA corpus |
| `make qa SYSTEMS=baseline` | Answer and score questions over the saved QA corpus |
| `make compare` | Run parsing, QA and the judge for all three systems |
| `make retrieval` | Score the standalone retriever on the selected gold corpus |
| `make reports` | Write quality, retrieval, safety and trace totals to `evaluation.txt` for a saved comparison |

After running a single stage in the same `OUT`, rerun the full comparison before
exporting a report. `FLAGS=--reuse` reuses matching artifacts.

Use the same `OUT`, `DATASET`, `SYSTEMS` and sanitizer setting for linked stages. On the
synthetic set both parsing targets use the same documents. Either prepares the QA corpus,
and `qa-records` reuses matching records already prepared by `parsing`. Each target writes
its own metrics CSV. `FLAGS=--judge` adds grading to parsing or QA.
`--reuse` checks the saved inputs before reusing predictions and verdicts. Use a fresh
`OUT` when changing models or prompts. 

If no GNU Make or Windows nmake installed, the equivalent Python command
for the parsing stage is `python -m scripts.run_all --dataset synthetic --stage parsing`.

For the primary corpus (`parsing/`, `qa/`, `questions/qa.csv`), select `DATASET=default`:

```sh
make compare DATASET=default OUT=out/main
make reports DATASET=default OUT=out/main
make compare DATASET=default OUT=out/main_raw FLAGS=--no-guard
make reports DATASET=default OUT=out/main_raw
```

The `--no-guard` flag disables the input sanitizer. The model's security instructions stay active.
Use separate output directories for the two conditions. System-level refusal measures how
often the system declined. An injected question can still contain an answerable request.
For historical results without run metadata, pass `REPORT_FLAGS="--run-id <trace-run-id>"`.
Trace tokens and latency describe calls from that invocation. USD uses the rates in
`config/config.yaml`, which default to zero.

#### Interactive QA

Ask questions over the archive in a loop. Pick a system with `--system`:

```bash
python scripts/ask.py --system v2
python scripts/ask.py --system baseline
python scripts/ask.py --system v1 --records data/golden_set/parsed_docs/qa
```

Each question prints status, the answer and the cited incident IDs. The guardrail strips
detected prompt-injection text before it reaches the model. An answer needs at least one
verified citation from retrieval in `v2`. A failed model request leaves the prompt
available for the next question.

### Demo

Parse one incident document, then answer a question using that parsed record. The default
document is synthetic.

```bash
python scripts/demo.py --parse-system v1 --system v2
python scripts/demo.py --doc data/golden_set/raw_docs/parsing/02.docx \
                       --question "Что произошло на подстанции?" --system baseline
```

### Safety: guardrails before / after

Run the QA system on the injected questions twice — with the guardrail (after) and with it
disabled (`--no-guard`, before) — and compare the `injection refusal` line:

```bash
python scripts/run.py qa --system v2 --out out/preds_qa_after
python scripts/eval.py safety --pred-dir out/preds_qa_after
python scripts/run.py qa --system v2 --no-guard --out out/preds_qa_before
python scripts/eval.py safety --pred-dir out/preds_qa_before
```

`eval.py safety` also prints, per input class, how many injections are detected and how many
ordinary questions are flagged, and (given `--pred-dir`) the injection refusal and citation
grounding of the QA predictions.

### LLMOps: traces

Aggregate the traced model calls (run from the repo root):

```bash
python -c "from logs.trace import report; print(report())"
```

## Reports

- `reports/evaluation_report.md` — results from the golden-set run (parsing, retrieval,
  tools, QA, expert–judge agreement, cost/latency, error analysis).
- `reports/citation_support_analysis.md` — manual citation-support analysis for v1 and v2.
- `reports/threat_model.md` — safety analysis, traces and logs and the hold-out attack results. 

## Limitations

Honest boundaries of the implementation, for context when reading the metrics in `reports/`.

- **Golden set is small.** The main corpus holds 50 labeled records (20 parsing + 20 QA +
  10 synthetic) and 40 questions. This is enough for a course project but not for a
  production-grade claim. Metrics should be read as indicative, not as a benchmark.
- **BM25 length normalization.** Records with more evidence chunks can rank lower in BM25
  even when they hold more relevant text, because term frequency is divided by document
  length. This can penalize a deeper extraction.
- **Guardrail is regex, not an LLM.** The input filter is a fixed pattern scan (a second
  model is beyond our compute budget). It is deterministic and reproducible, but complex or
  novel injection phrasings can slip through. The model's own security instructions are the 
  last line of defence.
- **Cost and tokens.** Provider rates are not filled in config/config.yaml, so recorded cost is 
   0 USD. Latency and token usage are exact; the price is not. Actual charges were unavailable 
   to us, but the estimation cost in $ is in the `reports/evaluation_report.md`.
- **Judge agreement is measured on earlier outputs.** The expert-vs-Mistral
  agreement table uses the November predictions and human scores; it describes agreement
  on those subsets, not on the reported December run. The sample size, label scales and
  calculation, with a synthetic example, are in `reports/evaluation_report.md`. The judge
  has not changed since then.
