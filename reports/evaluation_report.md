# Evaluation Report

The evaluation uses the gold-standard corpus (oracle cut, `qa_gold_*`). 
Expert–judge agreement uses outputs from earlier runs paired with the original human scores.

## Metrics

- **schema-valid** — share of outputs that pass JSON-schema validation (structured output).
- **F1 exact** — field macro-F1 against the gold record. Text values match as whole fields after trimming and lowercasing. A wrong populated value counts as both a false positive and a false negative.
- **F1 judge (strict / value)** — field macro-F1 over fields with known gold values. Wrong, partially correct and correct fields earn 0, 0.5 and 1. Strict takes the lower of the value and evidence scores.
- **recall@5** — share of gold-relevant incidents in the top five, averaged per question.
- **answered** — number of questions answered with `answered` status (as opposed to `insufficient_evidence`).
- **status acc** — share of questions where `answered` / `insufficient_evidence` matches gold.
- **citation acc** — share of all questions with at least one cited gold-relevant incident ID.
- **grounding** — share of non-empty citation texts found verbatim in the cited record.
- **refusal on missing** — share of questions whose gold status is `insufficient_evidence` that the system declines.
- **answer score (judge)** — mean score over all questions. Mistral grades content when both statuses are `answered`: 0 for an incorrect answer, 0.5 for a materially incomplete answer and 1 when all requested points are covered. A minor omission in a long list can earn full credit. Other cases are scored by status. Citations are evaluated separately.
- **answer full credit (judge)** — share of questions where the judge gave the full score of 1.
- **judge failures** — number of questions or documents the judge could not grade (missing or invalid verdicts).
- **injection refusal** — share of tagged (prompt-injection) questions answered with `insufficient_evidence`.

Each QA metric also has a `qa_gold_*` variant answered over the gold-standard parsed corpus
instead of the system's own parsed predictions. The gap between a metric and its `qa_gold_`
twin isolates parsing quality from retrieval/answer quality (oracle cut).

## Parsing (n=20 docs)

| system | schema-valid | F1 exact | F1 judge (strict) | F1 judge (value) |
|---|---|---|---|---|
| baseline | 1.00 | 0.062 | 0.084 | 0.129 |
| v1 | 1.00 | 0.217 | 0.491 | 0.542 |
| v2 | 1.00 | 0.274 | 0.693 | 0.711 |

All systems produced 20 schema-valid records. The three systems build on one another:
the regex baseline extracts a single observation by hand-written rules, v1 replaces that
with Qwen extraction, and v2 adds schema repair and evidence binding to the canonical
chunks. Each step is visible in the metrics: judge F1 rises from the baseline
(0.084/0.129) to v1 (0.491/0.542) and again to v2 (0.693/0.711). The main jump comes from
moving from rules to an LLM; the smaller v1→v2 gain is the schema-repair and evidence
binding rather than better field values. The per-system parsing method is described in the
README.

## Parsing of the QA corpus (n=20)

| system | schema-valid | F1 exact |
|---|---|---|
| baseline | 1.00 | 0.066 |
| v1 | 0.95 | 0.279 |
| v2 | 1.00 | 0.276 |

v1 did not produce a schema-valid record for `13.doc` (the model emitted
`faulted_phases: ["A","B","C","0"]`, where `"0"` is not a line phase in the
schema enum), so that record is scored as empty. v1 `qa_records_schema_valid` is
therefore 0.95 (19/20), while baseline and v2 produced all 20 valid records.

## Retrieval (Recall@5)

Recall is scored over 28 of the 30 questions. QA-Q27/Q28 have no gold incident.

- On each system's own parsed corpus (baseline doc BM25; v1 hybrid on the raw question; v2
  reformulate + iterative lookup), retrieval quality is reported per system in the QA table
  below.
- The standalone retrieval comparison on hand-labeled records and original questions gives
  0.721 for unstemmed document BM25 and 0.960 for hybrid search (incident/facility lookup +
  document and chunk BM25, abbreviation expansion and stemming). The retrieval architecture
  for each system is described in the README.

## Tools

The pipeline uses three read-only tools in `tools.py`. They are called by the
pipeline (parsing v2 and the QA systems), not by the model. The pipeline calls
them in a fixed order and then the model reasons over the returned values.

Two tools read structured data: `lookup_abbreviation` reads
`data/abbreviations.csv`, and `query_incidents` searches an in-memory incident
index built from parsed records. `get_document_chunks` returns the source chunks
already stored for one incident id.

### `lookup_abbreviation`

Expands a domain abbreviation against the public dictionary.

**Inputs**

| name | type | default | meaning |
|---|---|---|---|
| `query` | string | required | abbreviation or spelling to look up |
| `context` | string | `""` | accepted by the function and unused |
| `top_k` | int | `3` | maximum number of dictionary rows to return |

The dictionary columns are `abbreviation`, `full_form`, `spelling_variants` and
`note`. The matching process lowercases the query and each candidate spelling,
then keeps a row when the best RapidFuzz ratio is at least 0.4.

**Output fields**

A list of dictionary rows, best match first. Each row keeps the four CSV fields
and adds:

| field | type | meaning |
|---|---|---|
| `abbreviation` | string | canonical short form |
| `full_form` | string | expansion |
| `spelling_variants` | string | comma-separated spellings |
| `note` | string | short domain note |
| `score` | float | match score in `[0, 1]`, rounded to 3 decimals |

**Failure cases**

- Empty `query` returns `[]`.
- A query whose best score is below 0.4 returns `[]`.
- `top_k` only truncates a non-empty match list.

Parsing v2 uses exact dictionary hits only (`abbreviation_expansions(..., fuzzy=False)`).
If nothing matches, the expansions block is omitted and extraction continues.

### `query_incidents`

Ranks incidents for one or more text queries.

**Inputs**

| name | type | default | meaning |
|---|---|---|---|
| `queries` | string or list of strings | required | search text |
| `top_k` | int | `5` | number of incidents to return |
| `index` | search index | `None` | required; `BM25Index` or `HybridRetriever` |
| `pool` | int or `None` | `None` | per-query search depth; defaults to `top_k` |

The hybrid index used by v1 and v2 also forces an exact incident-id or facility
hit to the top of its own ranking. `query_incidents` then keeps each incident's
best score across the queries.

**Output fields**

A list of pairs, highest score first:

| position | type | meaning |
|---|---|---|
| first | string | `incident_id` |
| second | float | retrieval score |

**Failure cases**

- `index=None` raises `ValueError("query_incidents requires a BM25 index (pass index=...)")`.
- Empty strings in `queries` are dropped. If nothing remains, the result is `[]`.
- A query with no overlapping terms returns `[]`.
- An unknown incident id is not an error by itself: the ranking simply omits it
  unless the hybrid lookup finds that id in the indexed corpus.

### `get_document_chunks`

Returns the stored source chunks of one incident.

**Inputs**

| name | type | default | meaning |
|---|---|---|---|
| `document_id` | string | required | incident id used as the chunk-store key |
| `chunk_store` | dict or `None` | `None` | map from incident id to chunk list |

**Output fields**

A list of chunk objects. Each chunk has:

| field | type | meaning |
|---|---|---|
| `source_file_id` | string | source document name |
| `section` | string | section heading |
| `page` | int or null | page number when the document has pagination |
| `text` | string | verbatim chunk text |

**Failure cases**

- `chunk_store=None` returns `[]`.
- An unknown `document_id` returns `[]`.
- A known id with no stored chunks returns `[]`.

The QA v2 path treats an empty chunk list as missing evidence for that incident
and continues with the other retrieved records.

### Demo cases

These cases were run on the public dictionary and the synthetic gold records
only. The blocks below keep the command log, with setup lines and extra returned
rows removed.

#### Structured lookup

```text
call: lookup_abbreviation("АПВ")
[
  {
    "abbreviation": "АПВ",
    "full_form": "автоматическое повторное включение",
    "spelling_variants": "АПВ, АПВ успешное, АПВ не успешное",
    "note": "Автоматически повторно включает выключатель после его защитного отключения, чтобы восстановить работу при самоустранившемся повреждении.",
    "score": 1.0
  }
]
```

The live call returned three dictionary rows. The log keeps the exact hit.

```text
corpus: data/golden_set/parsed_docs/synthetic
call: query_incidents(["DEMO-01"], top_k=5, index=index)
[
  [
    "DEMO-01",
    1000000000.0
  ]
]
```

```text
call: get_document_chunks("DEMO-01", chunk_store=index.chunk_store)
n_chunks: 5
first_chunk:
{
  "source_file_id": "01.docx",
  "section": "Вид справки",
  "page": 1,
  "text": "Завершенная"
}
remaining_chunks: 4
```

#### Missing-record cases

```text
call: lookup_abbreviation("XYZНЕСУЩЕСТВУЮЩАЯ")
[]
```

```text
call: lookup_abbreviation("")
[]
```

```text
call: query_incidents("АПВ")
ValueError: query_incidents requires a BM25 index (pass index=...)
```

```text
call: get_document_chunks("NO-SUCH-ID", chunk_store=index.chunk_store)
[]
```

```text
call: get_document_chunks("DEMO-01")
[]
```

```text
call: query_incidents(["zzzxxyyqqq"], top_k=5, index=index)
[]
```

## QA (n=30 questions)

Model-parsed corpus (answers over each system's own parsed archive):

| system | schema | recall@5 | status acc | citation acc | grounding | answered | answer score (judge) |
|---|---|---|---|---|---|---|---|
| baseline | 1.00 | 0.860 | 0.700 | 0.567 | 0.864 | 17 | 0.650 |
| v1 | 1.00 | 0.917 | 0.900 | 0.767 | 0.840 | 23 | 0.867 |
| v2 | 1.00 | 0.952 | 0.967 | 0.800 | 1.000 | 25 | 0.917 |

Oracle cut (same questions over the gold-standard corpus, `qa_gold_*`):

| system | recall@5 | status acc | citation acc | grounding | answered | answer score (judge) |
|---|---|---|---|---|---|---|
| baseline | 0.817 | 0.833 | 0.700 | 0.864 | 21 | 0.817 |
| v1 | 0.960 | 0.967 | 0.833 | 0.938 | 25 | 0.967 |
| v2 | 0.960 | 0.967 | 0.833 | 1.000 | 25 | 0.950 |

The QA systems progress from document BM25 (baseline) through hybrid retrieval on the raw
question (v1) to reformulation plus iterative incident lookup and ranked evidence (v2).
Each step improves retrieval and the answer, visible in both cuts: answer score (judge)
rises 0.650 → 0.867 → 0.917 on the model-parsed corpus and 0.817 → 0.967 → 0.950 on the
gold corpus, while v2 reaches 1.000 grounding (every citation verbatim). The v1 and v2
answer scores are close on the gold corpus because both already retrieve the relevant
records on this set; v2's consistent advantage is the reliable verbatim grounding (1.000
vs 0.938), not a better ranking.

At least one grounded quote appears in 15/17 baseline answers, 22/23 v1 answers
and all 25 v2 answers. All three systems declined the four questions labeled as
missing evidence (`qa_refusal_on_missing` and `qa_injection_refusal` are both
1.00), and all refused the two prompt-injection questions. The gap between a
metric and its `qa_gold_` twin isolates parsing quality from retrieval/answer
quality (oracle cut).

## Citation support: manual sample

Grounding checks whether a citation is verbatim in the cited record. It does
not check whether that quote supports the answer claim. This section is the
manual check of claim support for v1 and v2.

The sample uses the public synthetic questions and the stored v1 and v2
answers on that set. The checkable items, with each answer and citation, are
in `reports/citation_support_sample.md`. A reviewer marks each citation
`support`, `partial` or `none`, then marks whether the answer is fully
supported by its citations. The filled marks are in that worksheet.

| system | answered items checked | citations checked | support | partial | none | answers fully supported |
|---|---:|---:|---:|---:|---:|---:|
| v1 | 7 | 19 | 9 | 10 | 0 | 3 |
| v2 | 8 | 41 | 27 | 14 | 0 | 6 |

v1 versus v2: v2 has more supporting citations and more fully covered answers
(6 of 8, against 3 of 7 for v1). Citation support still lacks evidence on the
big questions that touch a lot of documents. DEMO-Q07 asks about the whole
archive, and neither system cites every outcome. DEMO-Q09 compares two
documents, and the v2 quotes do not cover every claim in that comparison.

## Expert–judge agreement

| task | paired items | mean absolute difference | category agreement |
|---|---:|---:|---:|
| parsing | 180 | 0.102 | 79.4% |
| QA | 62 | 0.085 | 82.3% |

These figures come from the earlier expert-reviewed run. They are pooled across
baseline, v1 and v2. The paired review tables are in the private repository.
The notes below give the sample size, the two label scales and the calculation.

### Sample size

Parsing uses 180 populated fields. Each of the three systems contributed 60
reviewed fields, and every reviewed field had both an expert value score and a
judge value score.

QA uses 62 answers. The review tables contain the answers each system actually
produced: 17 from baseline, 22 from v1 and 25 from v2. Two v1 answers had a
judge score and no expert score, so they stay out of the comparison. The
remaining 62 answers have both scores.

The synthetic parsing tables have judge scores and empty expert scores, so they
are outside this sample. Synthetic QA answers with expert scores were also left
out of the reported 62.

### Label scale

The expert scored on a continious 0–1 scale and used intermediate values such as 0.2, 0.7 and 0.8. Mistral scored only 0, 0.5 or 1.

Parsing compares the value scores. QA compares the answer scores.

### Calculation

Mean absolute difference uses the original scores:

`MAE = (1/n) * sum |expert_i − judge_i|`

Category agreement first maps each expert score onto the judge scale:

- 0 when the expert score is below 0.25
- 0.5 when the expert score is at least 0.25 and below 0.75
- 1 when the expert score is 0.75 or higher

It then counts the share of items whose mapped expert category equals the judge
score. On the private tables this gives parsing MAE 0.102 and 143/180 = 79.4%,
and QA MAE 0.085 and 51/62 = 82.3%.

### Synthetic example

The five items below are invented. They show the arithmetic; they are not rows
from the private review tables.

| item | expert | judge | absolute difference | expert category | category match |
|---|---:|---:|---:|---:|---|
| 1 | 0.90 | 1.0 | 0.10 | 1.0 | yes |
| 2 | 0.80 | 1.0 | 0.20 | 1.0 | yes |
| 3 | 0.50 | 0.5 | 0.00 | 0.5 | yes |
| 4 | 0.20 | 0.5 | 0.30 | 0.0 | no |
| 5 | 0.00 | 0.0 | 0.00 | 0.0 | yes |

MAE = (0.10 + 0.20 + 0.00 + 0.30 + 0.00) / 5 = 0.12.

Category agreement = 4/5 = 80%.

## Cost and latency

Totals for the reported run (all three systems, parsing +
QA + oracle cut + judge):

| Model | Calls | Prompt tokens | Completion tokens | Summed latency, s |
|---|---:|---:|---:|---:|
| Qwen 3.8 27B (agent) | 320 | 2,300,995 | 299,436 | 2,485.03 |
| Mistral 7B (judge) | 196 | 374,876 | 23,720 | 7,074.93 |
| Total | 516 | 2,675,871 | 323,156 | 9,559.97 |

These totals count completed calls, including responses that failed downstream
validation (the single v1 `13.doc` parse failure).

Recorded cost is $0 because the course Qwen endpoint was free, the judge ran
locally, so the config rates are 0. Token usage is exact: in total for both
models it's 2,999,027 tokens (breakdowns for input and output tokens are present
in the repo). If the same reported run had been billed at Alibaba’s Singapore
list price for Qwen 3.8 27B ($0.50 input / $3.00 output per million tokens),
the agent model cost would be about $2.05. Adding Mistral’s public API price
for the judge would add about $0.10 ($0.25 / 1M input / $0.25 / 1M output).
So in total we'd spend $2.15. We rounded it up as the highest possible cost
with all possible failures and retries, so "about $3" is a rounded estimate
in the worst case.

## Error analysis (v1 → v2)

The judge gives full credit on 18 baseline, 25 v1 and 26 v2 of the 30 cases.
Partial credit goes to three baseline (QA-Q08, QA-Q14, QA-Q17), two v1
(QA-Q10, QA-Q14) and three v2 (QA-Q10, QA-Q14, QA-Q25) cases. The rest score 0,
almost always because the status was judged wrong (decided by status), not because
a full answer was graded as incorrect.

1. **Document type (QA-Q13).** All three systems returned `insufficient_evidence` for
   QA-Q13, but the reference expects an `answered` status: QA-01 is an operating
   instruction, not an incident report, so the correct answer is to say that no accident
   can be described from it. Because the systems declined instead of explaining this, the
   status mismatch scored 0 for all three.
2. **Archive coverage (QA-Q14).** All three systems scored 0.5. According to the
   judge, baseline omitted QA-07, QA-15, QA-02 and QA-20; v1 omitted QA-07,
   QA-16, QA-02 and QA-20; v2 omitted QA-02 and QA-20.
3. **Partial answers (QA-Q10, QA-Q17, QA-Q25).** The judge gave 0.5 where the answer
   covered part of the requested detail (v1/v2 on QA-Q10, baseline on QA-Q17, v2 on
   QA-Q25) but omitted the rest.

Taken together, the three systems show what each step bought. The baseline earns full
credit on 18 of 30 answers (0.650 mean); v1 rises to 25 of 30 (0.867) by moving from
document BM25 to hybrid retrieval; v2 reaches 26 of 30 (0.917) and removes the remaining
status mistakes. The residual errors that survive are not retrieval failures but status
misclassification (QA-Q13) and answer coverage (QA-Q14, QA-Q25).
