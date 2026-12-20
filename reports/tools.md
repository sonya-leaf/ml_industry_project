# Tool contracts

The pipeline uses three read-only tools in `tools.py`. They are called by pipeline (parsing v2 and the QA systems), not by the model. Pipeline calls them in a fixed order and then model reasons over the returned values.

Two tools read structured data: `lookup_abbreviation` reads
`data/abbreviations.csv`, and `query_incidents` searches an in-memory incident
index built from parsed records. `get_document_chunks` returns the source chunks
already stored for one incident id.

## `lookup_abbreviation`

Expands a domain abbreviation against the public dictionary.

**Inputs**

| name | type | default | meaning |
|---|---|---|---|
| `query` | string | required | abbreviation or spelling to look up |
| `context` | string | `""` | accepted by the function and unused |
| `top_k` | int | `3` | maximum number of dictionary rows to return |

The dictionary columns are `abbreviation`, `full_form`, `spelling_variants` and
`note`. The matching process lowercases the query and each candidate spelling, then keeps a row when the best RapidFuzz ratio is at least 0.4.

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

## `query_incidents`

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

## `get_document_chunks`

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

## Demo cases

These cases were run on the public dictionary and the synthetic gold records
only. The blocks below keep the command log, with setup lines and extra returned
rows removed.

### Structured lookup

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

### Missing-record cases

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
