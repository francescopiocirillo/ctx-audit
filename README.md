# ctx-audit

Deterministic Python CLI to measure chunk utilization, position drop-off, and context waste in RAG JSONL traces.

Built in public by Francesco Pio Cirillo ([@francescopio_c](https://x.com/francescopio_c)).

## Why ctx-audit

Most RAG pipelines track retrieval recall and final answer quality, then ignore the gap between them: retrieved chunks that enter the prompt and never ground the response.

Common failure mode in production traces: the retriever returns the right paragraph at rank 5 or 6, surrounded by near-duplicate sliding-window chunks from the same document. The model grounds its answer on ranks 1 and 2, ignores the middle of the context window, and you still pay for every unused token.

Running an LLM-as-a-judge on every trace to detect this is slow and expensive. `ctx-audit` runs locally in milliseconds with zero runtime dependencies and computes three deterministic metrics:

1. **Chunk Utilization Rate (CUR):** fraction of retrieved chunks grounded in the generated response via TF-IDF cosine and n-gram span overlap (or a pluggable custom local embedding scorer).
2. **Position Drop Curve:** CUR aggregated by rank (`#1..#k`) to expose lost-in-the-middle drop-off directly on your own traces.
3. **Context Waste Ratio (CWR):** fraction of context tokens spent on ignored or near-duplicate chunks (configurable similarity threshold, default `0.85`), plus projected wasted and saved tokens per 10,000 queries.

When traces include `reference_answer`, `ctx-audit` also reports normalized Exact Match (EM) and token-level F1.

## Quick install

Requires Python 3.10+. Zero external runtime dependencies.

```bash
pip install ctx-audit
```

Or install from source in editable mode:

```bash
git clone https://github.com/francescopiocirillo/ctx-audit.git
cd ctx-audit
pip install -e ".[dev]"
pytest
```

## Usage

### Trace JSONL schema

Each line is a JSON object:

```json
{
  "id": "q001",
  "query": "How does PagedAttention manage KV-cache memory?",
  "retrieved_chunks": [
    {"id": "c1", "text": "PagedAttention partitions each request KV cache into fixed-size physical memory blocks...", "score": 0.91},
    {"id": "c2", "text": "...", "score": 0.84}
  ],
  "response": "PagedAttention partitions the KV cache into fixed-size physical blocks...",
  "prompt_tokens": 680,
  "reference_answer": "Optional ground-truth answer for EM and token F1."
}
```

`prompt_tokens`, `reference_answer`, `score`, and `id` are optional. If `prompt_tokens` is omitted, `ctx-audit` estimates prompt token count deterministically from chunk and query text.

### Audit a single trace file

```bash
ctx-audit report benchmarks/baseline_k10.jsonl
```

### Compare two retrieval configs side by side

```bash
ctx-audit diff benchmarks/baseline_k10.jsonl benchmarks/mmr_k5.jsonl --out benchmarks/report.html
```

Both commands support `--dup-threshold` (default `0.85`), `--util-threshold` (default `0.18`), and `--json` for CI pipelines.

## Offline replay benchmark

The repository ships a deterministic offline replay benchmark (`benchmarks/generate_replay.py`, seed `42`, 100 multi-paragraph technical QA queries, zero API keys required) comparing:

- **Baseline (`baseline_k10.jsonl`):** raw dense `top_k=10` retrieval with overlapping sliding-window near-duplicates and lost-in-the-middle drop-off across middle ranks.
- **Optimized (`mmr_k5.jsonl`):** MMR deduplication (removing near-duplicates at similarity `>= 0.85`) plus edge rank reordering at `top_k=5`.

Reproduce all numbers locally:

```bash
python benchmarks/generate_replay.py
ctx-audit diff benchmarks/baseline_k10.jsonl benchmarks/mmr_k5.jsonl --out benchmarks/report.html
```

Exact verified CLI output:

```text
ctx-audit diff: baseline_k10.jsonl -> mmr_k5.jsonl
Traces: 100 vs 100 | Thresholds: dup=0.85, util=0.18

Metric                             Baseline    Optimized          Delta
------------------------------------------------------------------------
Chunk Utilization Rate (CUR)          12.6%        32.0%        +19.4 pp
Context Waste Ratio (CWR)             86.8%        66.0%        -20.8 pp
Near-duplicate chunk rate             30.0%         0.0%        -30.0 pp
Mean prompt tokens                    688.5        377.1         -45.2%
Wasted tokens / 10k queries       5,381,900    2,036,900     -3,345,000
Answer Exact Match (EM)               23.0%        65.0%        +42.0 pp
Answer Token F1                       50.9%        80.3%        +29.5 pp

Projected prompt token savings per 10k queries: 3,113,900 tokens (45.2% reduction)
```

| Metric | Baseline (`top_k=10`) | Optimized (`mmr_k5`) | Delta |
|---|---:|---:|---:|
| Chunk Utilization Rate (CUR) | 12.6% | 32.0% | +19.4 pp |
| Context Waste Ratio (CWR) | 86.8% | 66.0% | -20.8 pp |
| Near-duplicate chunk rate | 30.0% | 0.0% | -30.0 pp |
| Mean prompt tokens | 688.5 | 377.1 | -45.2% |
| Wasted tokens / 10k queries | 5,381,900 | 2,036,900 | -3,345,000 |
| Answer Exact Match (EM) | 23.0% | 65.0% | +42.0 pp |
| Answer Token F1 | 50.9% | 80.3% | +29.5 pp |

## Python API and custom local embedding scorer

You can plug in any local embedding or cross-encoder scorer via the `scorer` callback:

```python
from ctx_audit import audit_traces, load_traces

traces = load_traces("benchmarks/baseline_k10.jsonl")

def my_local_scorer(chunk_text: str, response_text: str) -> float:
    # Return a grounding score in [0.0, 1.0] using your local embedding model
    ...

report = audit_traces(traces, dup_threshold=0.85, util_threshold=0.40, scorer=my_local_scorer)
```

## Honest limitations

- **Heavy paraphrasing:** lexical TF-IDF and n-gram overlap undercounts answers that heavily rephrase source passages without reusing domain terms. Plug in a local embedding scorer for semantic matching when needed.
- **Short binary or numeric answers:** one-word outputs ("yes", "no", "42") carry too few content tokens for reliable lexical attribution.
- **Offline replay benchmark:** the bundled `benchmarks/*.jsonl` files are a deterministic offline replay designed to test and demonstrate the metrics without API keys, not a claim about every live production corpus. Always run `ctx-audit` on your own traces.

Use `ctx-audit` as a fast, deterministic first filter before spending budget on slower model-based evaluators.

## License

MIT License. See [LICENSE](LICENSE).
