# ctx-audit

Deterministic Python CLI to measure chunk utilization, position drop-off, and context waste in RAG JSONL traces.

Built in public by Francesco Pio Cirillo ([@francescopio_c](https://x.com/francescopio_c)).

## Why ctx-audit

Most RAG pipelines track retrieval recall and final answer quality, then ignore what happens between them: retrieved chunks that enter the prompt and never ground the response.

Common failure mode in production traces: the retriever returns useful context alongside near-duplicate or irrelevant chunks, the model relies mostly on the top ranks, and you still pay for every unused prompt token.

Running an LLM-as-a-judge on every trace to detect this is slow and expensive. \`ctx-audit\` runs locally on CPU with zero external runtime dependencies and computes three deterministic metrics:

1. **Chunk Utilization Rate (CUR):** fraction of retrieved chunks grounded in the generated response via TF-IDF cosine and n-gram span overlap (or a pluggable custom local embedding scorer).
2. **Position Drop Curve:** CUR aggregated by rank (\`#1..#k\`) to expose rank drop-off directly on your own traces.
3. **Context Waste Ratio (CWR):** fraction of context tokens spent on ignored or near-duplicate chunks (configurable similarity threshold, default \`0.85\`), plus projected wasted tokens per 10,000 queries.

When traces include \`reference_answer\`, \`ctx-audit\` also reports normalized Exact Match (EM) and token-level F1.

## Quick install

Requires Python 3.10+. Zero external runtime dependencies.

\`\`\`bash
pip install git+https://github.com/francescopiocirillo/ctx-audit.git
\`\`\`

Or clone and install in editable mode for development:

\`\`\`bash
git clone https://github.com/francescopiocirillo/ctx-audit.git
cd ctx-audit
pip install -e ".[dev]"
pytest
\`\`\`

## Usage

### Trace JSONL schema

Each line is a JSON object:

\`\`\`json
{
  "id": "msmarco:001",
  "query": "where in norway is utoya island",
  "retrieved_chunks": [
    {"id": "d1", "text": "Utoya is an island in the Tyrifjorden lake in Hole municipality...", "score": 0.91},
    {"id": "d2", "text": "...", "score": 0.84}
  ],
  "response": "Utoya Island is in the Tyrifjorden lake in Hole municipality, Norway.",
  "prompt_tokens": 850,
  "reference_answer": "Optional ground-truth answer for EM and token F1."
}
\`\`\`

\`prompt_tokens\`, \`reference_answer\`, \`score\`, and \`id\` are optional. If \`prompt_tokens\` is omitted, \`ctx-audit\` estimates prompt token count deterministically from chunk and query text.

### Audit a single trace file

\`\`\`bash
ctx-audit report benchmarks/ragbench_msmarco_100.jsonl
\`\`\`

### Compare two trace files side by side

\`\`\`bash
ctx-audit diff benchmarks/ragbench_msmarco_100.jsonl benchmarks/ragbench_expertqa_100.jsonl --out benchmarks/report.html
\`\`\`

Both commands support \`--dup-threshold\` (default \`0.85\`), \`--util-threshold\` (default \`0.18\`), and \`--json\` for CI pipelines.

## Real-data benchmark: RAGBench (\`galileo-ai/ragbench\`, CC-BY-4.0)

\`ctx-audit\` is benchmarked on **1,124 real public RAG test traces (6,423 retrieved chunks)** across four subsets of [\`galileo-ai/ragbench\`](https://huggingface.co/datasets/galileo-ai/ragbench) (CC-BY-4.0; Friel et al., 2024): \`msmarco\`, \`techqa\`, \`expertqa\`, and \`delucionqa\`.

Zero synthetic data, zero API keys, and zero external dependencies are required to reproduce every number on CPU:

\`\`\`bash
python benchmarks/run_ragbench.py --save-results benchmarks/ragbench_results.json
\`\`\`

For instant offline runs without downloading the full test splits, the repository bundles two 100-trace real samples extracted directly from \`galileo-ai/ragbench\` (\`benchmarks/ragbench_msmarco_100.jsonl\` and \`benchmarks/ragbench_expertqa_100.jsonl\`).

### Verified results (\`dup=0.85\`, \`util=0.18\`, CPU-only)

| Subset (\`test\`) | Traces | Chunks | CUR | CWR | Near-dup | Mean prompt tok | Wasted tok / 10k | GT Acc / F1\* | CPU time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| \`msmarco\` | 423 | 3,487 | 51.4% | 47.5% | 3.87% | 858.5 | 3,890,047 | 75.8% / 75.1% | 1.79s |
| \`techqa\` | 314 | 1,570 | 48.7% | 45.6% | 6.24% | 4,828.9 | 21,469,713 | 65.4% / 49.8% | 3.41s |
| \`expertqa\` | 203 | 814 | 45.5% | 27.0% | 0.98% | 2,218.5 | 5,838,374 | 76.2% / 75.6% | 1.08s |
| \`delucionqa\` | 184 | 552 | 75.4% | 24.9% | 12.32% | 1,037.0 | 2,472,228 | 73.0% / 81.5% | 0.30s |
| **Pooled** | **1,124** | **6,423** | **52.1%** | **41.0%** | **4.81%** | **2,242.5** | **8,920,872** | **73.0% / 71.5%** | **6.45s** |

\* **GT Acc / F1:** chunk-level agreement between \`ctx-audit\`'s zero-cost deterministic scorer and RAGBench's ground-truth sentence utilization annotations (\`all_utilized_sentence_keys\`) across all 6,423 retrieved chunks (pooled precision \`65.0%\`, recall \`79.5%\`).

Key findings on real RAGBench traces:

- **Context waste is substantial in real traces:** across all 1,124 traces, \`41.0%\` of context tokens go unused (\`8.92M\` wasted tokens per 10,000 queries), rising to \`21.47M\` wasted tokens per 10,000 queries on long IT support documents (\`techqa\`, \`4,828.9\` mean prompt tokens).
- **Clear rank drop-off:** pooled utilization falls from \`62.3%\` at rank \`#1\` to \`45.4%\` at rank \`#5\` and \`43.0%\` at rank \`#9\`. On \`expertqa\`, utilization drops from \`58.1%\` at rank \`#1\` to \`14.8%\` at rank \`#7\`.
- **Near-duplicates show up in real corpora:** \`12.32%\` of retrieved chunks in \`delucionqa\` (vehicle manuals) and \`6.24%\` in \`techqa\` exceed the \`0.85\` similarity threshold.
- **Utilization tracks adherence:** traces labeled adherent in RAGBench (\`n=818\`) average \`60.0%\` CUR vs \`44.3%\` CUR on non-adherent traces (\`n=306\`, \`+15.7 pp\` gap; \`+30.5 pp\` on \`expertqa\`).

## Python API and custom local embedding scorer

You can plug in any local embedding or cross-encoder scorer via the \`scorer\` callback:

\`\`\`python
from ctx_audit import audit_traces, load_traces

traces = load_traces("benchmarks/ragbench_msmarco_100.jsonl")

def my_local_scorer(chunk_text: str, response_text: str) -> float:
    # Return a grounding score in [0.0, 1.0] using your local embedding model
    ...

report = audit_traces(traces, dup_threshold=0.85, util_threshold=0.40, scorer=my_local_scorer)
\`\`\`

## Honest limitations

- **Shared domain boilerplate:** on \`techqa\` (long IBM technical manuals averaging 4,829 prompt tokens), unrelated chunks often share boilerplate product terminology with the answer. Recall stays high (\`85.1%\`), but lexical precision drops to \`35.2%\` (\`49.8%\` F1). For long boilerplate-heavy docs, raise \`--util-threshold\` or plug in a local embedding scorer.
- **Heavy paraphrasing:** lexical TF-IDF and n-gram overlap undercounts answers that rephrase source passages without reusing domain terms.
- **Short binary or numeric answers:** one-word outputs ("yes", "no", "42") carry too few content tokens for reliable lexical attribution.

Use \`ctx-audit\` as a fast, deterministic first filter before spending budget on slower model-based evaluators.

## Attribution and license

- Code: MIT License. See [LICENSE](LICENSE).
- Bundled real trace samples (\`benchmarks/ragbench_*_100.jsonl\`) are sourced from [\`galileo-ai/ragbench\`](https://huggingface.co/datasets/galileo-ai/ragbench) under **CC-BY-4.0**.
