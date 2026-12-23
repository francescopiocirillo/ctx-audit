# ctx-audit

Deterministic Python CLI to measure chunk utilization, position drop-off, and context waste in RAG JSONL traces.

Built in public by Francesco Pio Cirillo ([@francescopio_c](https://x.com/francescopio_c)).

## Why ctx-audit

Most RAG pipelines track retrieval recall and final answer quality, then ignore what happens between them: retrieved chunks that enter the prompt and never ground the response.

Running an LLM-as-a-judge on every trace to detect unused or near-duplicate chunks is slow and expensive. \`ctx-audit\` runs locally on CPU with zero external runtime dependencies and computes three deterministic metrics:

1. **Chunk Utilization Rate (CUR):** fraction of retrieved chunks grounded in answer-specific response content. By default, \`ctx-audit\` excludes query tokens (so chunks that merely echo the question are not credited), uses a bounded sliding window over chunk tokens (avoiding long-document token-set bias), and blends TF-IDF cosine, local window support, and novel bigram overlap (with a callback hook for any local embedding scorer).
2. **Position Drop Curve:** CUR aggregated by rank (\`#1..#k\`) to show whether your specific corpus drops off by rank or stays flat.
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

Both commands support \`--dup-threshold\` (default \`0.85\`), \`--util-threshold\` (default \`0.20\`), and \`--json\` for CI pipelines.

## Real-data benchmark: RAGBench (\`galileo-ai/ragbench\`, CC-BY-4.0)

\`ctx-audit\` is benchmarked on **1,124 real public RAG test traces (6,423 retrieved chunks)** across four subsets of [\`galileo-ai/ragbench\`](https://huggingface.co/datasets/galileo-ai/ragbench) (CC-BY-4.0; Friel et al., 2024): \`msmarco\`, \`techqa\`, \`expertqa\`, and \`delucionqa\`.

Because each subset has a different retrieval depth (\`k=3\` to \`k=10\`), all metrics, position curves, and adherence splits are reported **per subset** rather than pooled across variable-\`k\` corpora.

Zero synthetic data, zero API keys, and zero external dependencies are required to reproduce every number on CPU (total runtime \`6.00s\`):

\`\`\`bash
python benchmarks/run_ragbench.py --save-results benchmarks/ragbench_results.json
\`\`\`

For instant offline runs without downloading the full test splits, the repository bundles two 100-trace real samples extracted directly from \`galileo-ai/ragbench\` (\`benchmarks/ragbench_msmarco_100.jsonl\` and \`benchmarks/ragbench_expertqa_100.jsonl\`).

### Verified per-subset results (\`dup=0.85\`, \`util=0.20\`, CPU-only)

| Subset (\`test\`) | Traces | Mean \`k\` | CUR | Est CWR | GT CWR\* | CWR gap | Near-dup | Wasted tok / 10k | GT Acc / P / R / F1\* | CPU time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| \`msmarco\` | 423 | 8.24 | 36.6% | 62.6% | 53.2% | +9.4 pp | 3.87% | 5,129,433 | 77.8% / 82.4% / 65.6% / 73.0% | 1.29s |
| \`techqa\` | 314 | 5.00 | 25.3% | 72.0% | 80.7% | -8.7 pp | 6.24% | 33,949,777 | 83.8% / 57.7% / 72.5% / 64.2% | 3.23s |
| \`expertqa\` | 203 | 4.01 | 34.2% | 46.8% | 40.6% | +6.2 pp | 0.98% | 10,122,266 | 74.2% / 88.5% / 58.0% / 70.1% | 1.10s |
| \`delucionqa\` | 184 | 3.00 | 66.7% | 32.6% | 23.2% | +9.5 pp | 12.32% | 3,242,391 | 79.9% / 88.0% / 82.9% / 85.4% | 0.39s |

\* **GT CWR and GT Acc / P / R / F1:** evaluated directly against RAGBench's sentence-level ground-truth utilization annotations (\`all_utilized_sentence_keys\`) across all 6,423 retrieved chunks at \`$0\` API cost.

Key per-subset findings on real RAGBench traces:

- **Context waste varies widely by domain and tracks ground truth within 6.2 to 9.5 pp:** estimated CWR ranges from \`32.6%\` on \`delucionqa\` (GT \`23.2%\`) up to \`72.0%\` on \`techqa\` (GT \`80.7%\`, \`33.95M\` wasted tokens per 10,000 queries on long 4,829-token IT support manuals).
- **Rank drop-off is corpus-dependent:** \`expertqa\` drops sharply from \`42.9%\` at rank \`#1\` (\`43.6%\` at \`#2\`) down to \`14.8%\` at rank \`#7\`; \`delucionqa\` drops from \`88.6%\` (\`#1\`) to \`50.5%\` (\`#3\`); \`techqa\` drops from \`36.0%\` (\`#1\`) to \`21.7%\` (\`#5\`). By contrast, \`msmarco\` stays nearly flat (\`40.0%\` at \`#1\`, \`39.6%\` at \`#8\`, \`39.4%\` at \`#10\`).
- **Near-duplicates appear in real retrieval pipelines:** \`12.32%\` of retrieved chunks in \`delucionqa\` (vehicle manuals) and \`6.24%\` in \`techqa\` exceed the \`0.85\` similarity threshold.
- **Per-subset adherence split:** adherent traces have higher mean CUR on \`expertqa\` (\`59.8%\` vs \`30.3%\`, \`+29.5 pp\`), \`msmarco\` (\`38.2%\` vs \`30.3%\`, \`+7.9 pp\`), and \`techqa\` (\`28.0%\` vs \`21.5%\`, \`+6.5 pp\`), while \`delucionqa\` has only 12 non-adherent traces (\`66.3%\` vs \`72.2%\`, \`-5.9 pp\`).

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

- **Shared domain boilerplate on zero-grounding traces:** on \`techqa\` (long IBM technical manuals averaging 4,829 prompt tokens), 79 of 314 traces have zero ground-truth utilized chunks; \`ctx-audit\` still flags \`60/395\` (\`15.2%\`) of those chunks as utilized due to shared product terminology, keeping \`techqa\` precision at \`57.7%\`. Raising \`--util-threshold\` or plugging in a local embedding scorer reduces this further.
- **Heavy paraphrasing:** lexical TF-IDF and n-gram overlap undercounts answers that rephrase source passages without reusing domain terms (visible in \`expertqa\` recall at \`58.0%\` despite \`88.5%\` precision).
- **Short binary or numeric answers:** one-word outputs ("yes", "no", "42") carry too few novel content tokens for reliable lexical attribution.

Use \`ctx-audit\` as a fast, deterministic first filter before spending budget on slower model-based evaluators.

## Attribution and license

- Code: MIT License. See [LICENSE](LICENSE).
- Bundled real trace samples (\`benchmarks/ragbench_*_100.jsonl\`) are sourced from [\`galileo-ai/ragbench\`](https://huggingface.co/datasets/galileo-ai/ragbench) under **CC-BY-4.0**.
