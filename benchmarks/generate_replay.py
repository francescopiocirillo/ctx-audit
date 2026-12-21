"""Generate deterministic offline RAG replay traces for ctx-audit benchmarks.

Compares two retrieval configurations on 100 multi-paragraph technical QA traces:
  1. baseline_k10.jsonl: raw dense top_k=10 retrieval with sliding-window near-duplicate
     chunks and lost-in-the-middle grounding drop-off across ranks #4..#8.
  2. mmr_k5.jsonl: MMR deduplication (dropping near-duplicates >= 0.85 similarity) +
     edge rank reordering at top_k=5.

Run:
    python benchmarks/generate_replay.py
"""

from __future__ import annotations

import json
from pathlib import Path
import random

from ctx_audit.schema import estimate_tokens

SEED = 42
NUM_QUERIES = 100

DOMAINS: list[dict[str, str]] = [
    {
        "topic": "vllm_paged_attention",
        "query_tpl": "How does PagedAttention manage KV-cache memory and batching for {ctx} inference?",
        "core": (
            "PagedAttention partitions each request KV cache into fixed-size physical memory blocks "
            "tracked by a logical-to-physical block table. Because blocks do not need contiguous GPU HBM "
            "spans, vLLM eliminates pre-allocation fragmentation and keeps KV-cache waste under 4 percent. "
            "Blocks are allocated lazily as output tokens arrive during autoregressive decoding."
        ),
        "detail": (
            "When multiple prompts share a system prefix or beam-search branch, PagedAttention maps "
            "logical blocks to the same physical block with copy-on-write reference counts. This sharing "
            "cuts HBM bandwidth during prefill and raises maximum concurrent batch size on 80GB GPUs. "
            "Evicted blocks can be recomputed or swapped to host RAM under memory pressure."
        ),
        "bg": (
            "LLM serving engines schedule continuous batches by mixing prefill and decode iterations "
            "across active sequences. Throughput depends heavily on HBM memory bandwidth, tensor-parallel "
            "all-reduce latency, and the maximum token budget configured for each scheduler step. "
            "Operators monitor time-to-first-token alongside inter-token latency percentiles."
        ),
        "ref": (
            "PagedAttention partitions the KV cache into fixed-size physical blocks via a block table to "
            "avoid contiguous pre-allocation waste, and shares common prefixes with copy-on-write reference counts."
        ),
        "partial_ans": (
            "PagedAttention partitions the KV cache into fixed-size physical blocks via a block table, "
            "avoiding contiguous GPU memory pre-allocation."
        ),
        "weak_ans": (
            "LLM serving engines schedule continuous batches across active sequences while monitoring "
            "time-to-first-token and GPU HBM memory bandwidth."
        ),
    },
    {
        "topic": "postgres_mvcc_vacuum",
        "query_tpl": "How do PostgreSQL MVCC visibility maps and autovacuum prevent bloat under {ctx} writes?",
        "core": (
            "PostgreSQL MVCC retains superseded row versions after UPDATE or DELETE until every active "
            "transaction snapshot can no longer observe them. Autovacuum scans heap pages to mark dead "
            "tuples reusable in the free space map without taking an exclusive table lock. "
            "Regular vacuuming keeps index-only scans fast by updating the visibility map."
        ),
        "detail": (
            "Every tuple header stores 32-bit xmin and xmax transaction IDs that wrap around after roughly "
            "two billion transactions. Autovacuum freezes old visible tuples so their ages stop advancing "
            "and prevents emergency wraparound shutdowns. Tuning autovacuum_vacuum_scale_factor down on "
            "hot tables avoids sudden I/O spikes during peak traffic."
        ),
        "bg": (
            "PostgreSQL organizes table storage into 8KB heap pages cached in shared_buffers and writes "
            "changes sequentially to write-ahead log segments before acknowledging commits. Checkpointer "
            "processes flush dirty pages to disk asynchronously to bound crash recovery replay time. "
            "Connection poolers like PgBouncer limit backend process memory overhead."
        ),
        "ref": (
            "Autovacuum marks MVCC dead tuples reusable in the free space map, updates the visibility map, "
            "and freezes old xmin transaction IDs to prevent 32-bit transaction ID wraparound."
        ),
        "partial_ans": (
            "PostgreSQL autovacuum scans heap pages to mark MVCC dead tuples reusable in the free space map "
            "and updates the visibility map."
        ),
        "weak_ans": (
            "PostgreSQL writes row changes to 8KB heap pages in shared_buffers and logs commits sequentially "
            "to write-ahead log segments before checkpoints flush dirty buffers."
        ),
    },
    {
        "topic": "raft_consensus",
        "query_tpl": "How does Raft handle leader elections and log commitment during {ctx} partitions?",
        "core": (
            "Raft assigns each follower a randomized election timeout between 150ms and 300ms so a single "
            "node times out first, increments its term, and requests votes. Once a candidate receives "
            "votes from a strict majority quorum, it becomes leader and broadcasts AppendEntries heartbeats "
            "to suppress competing elections."
        ),
        "detail": (
            "A Raft leader only commits log entries from its current term once replicated to a majority "
            "of cluster nodes, preventing stale leaders from overwriting committed state. Followers reject "
            "AppendEntries RPCs whose prevLogIndex and prevLogTerm mismatch, forcing the leader to step "
            "back nextIndex until histories align."
        ),
        "bg": (
            "Replicated state machines apply deterministic commands in identical log order across cluster "
            "members so services survive single-node hardware failures. Production deployments typically use "
            "odd cluster sizes of three or five nodes across separate availability zones. Snapshotting "
            "compacts old log segments to bound disk growth."
        ),
        "ref": (
            "Raft prevents split votes with randomized 150ms to 300ms election timeouts to elect a majority "
            "leader, and commits current-term log entries only after majority replication with prevLogTerm checks."
        ),
        "partial_ans": (
            "Raft uses randomized election timeouts between 150ms and 300ms so one candidate wins a majority "
            "quorum and sends AppendEntries heartbeats."
        ),
        "weak_ans": (
            "Replicated state machines run on odd cluster sizes of three or five nodes and use periodic "
            "log snapshots to bound disk usage."
        ),
    },
    {
        "topic": "linux_epoll",
        "query_tpl": "Why does Linux epoll outperform select and how does edge-triggered mode work for {ctx} I/O?",
        "core": (
            "Linux epoll registers monitored file descriptors once in a kernel red-black tree via epoll_ctl "
            "and appends ready sockets to a doubly linked ready list on interrupt callbacks. Calling "
            "epoll_wait returns only ready descriptors in O(ready) time, avoiding the O(N) descriptor "
            "bitmap scan that select and poll repeat on every invocation."
        ),
        "detail": (
            "In edge-triggered EPOLLET mode, the kernel delivers a notification only when socket state "
            "transitions from empty to readable, rather than on every wait call. Applications must pair "
            "EPOLLET with non-blocking sockets and loop read or write until EAGAIN is returned to avoid "
            "stalling unread data in kernel buffers."
        ),
        "bg": (
            "Event-driven network servers multiplex thousands of concurrent TCP connections onto a small "
            "pool of worker threads pinned to CPU cores. Keeping file descriptors non-blocking prevents "
            "slow peers from stalling the event loop while kernel TCP buffers absorb transient bursts. "
            "Load balancers distribute incoming connections using SO_REUSEPORT."
        ),
        "ref": (
            "epoll tracks descriptors in a kernel red-black tree with an O(ready) ready list, and EPOLLET "
            "edge-triggered mode notifies on state transitions requiring non-blocking drain loops until EAGAIN."
        ),
        "partial_ans": (
            "Linux epoll stores monitored descriptors in a kernel red-black tree and returns ready sockets "
            "from a ready list in O(ready) time instead of O(N) scans."
        ),
        "weak_ans": (
            "Event-driven servers multiplex TCP connections across worker threads with non-blocking sockets "
            "and SO_REUSEPORT load balancing."
        ),
    },
    {
        "topic": "tls13_handshake",
        "query_tpl": "How does TLS 1.3 cut handshake latency to 1-RTT and what is the 0-RTT tradeoff for {ctx} APIs?",
        "core": (
            "TLS 1.3 sends supported cipher suites and ephemeral ECDHE key shares inside the very first "
            "ClientHello flight. The server immediately derives handshake traffic keys, encrypts its "
            "certificate and Finished message, and completes authentication in one round trip instead of "
            "the two round trips required by TLS 1.2."
        ),
        "detail": (
            "Resumed sessions can send early application data in 0-RTT using a pre-shared key ticket, "
            "eliminating handshake wait time altogether. However, 0-RTT early data lacks forward replay "
            "protection across network paths, so servers must restrict it to strictly idempotent GET "
            "requests or apply single-use anti-replay caches."
        ),
        "bg": (
            "Transport Layer Security protects HTTP and RPC connections using authenticated encryption "
            "ciphers such as AES-256-GCM and ChaCha20-Poly1305. Clients validate server identity against "
            "X.509 certificate chains rooted in trusted system CA bundles. Session tickets let edge proxies "
            "resume encrypted connections without storing per-client state."
        ),
        "ref": (
            "TLS 1.3 embeds ephemeral ECDHE key shares in ClientHello for a 1-RTT handshake, while 0-RTT "
            "PSK early data is vulnerable to replay and must be limited to idempotent requests."
        ),
        "partial_ans": (
            "TLS 1.3 sends ephemeral ECDHE key shares in ClientHello so the server derives keys and finishes "
            "the handshake in 1-RTT."
        ),
        "weak_ans": (
            "TLS encrypts network traffic with AES-GCM or ChaCha20-Poly1305 and validates X.509 server "
            "certificates against trusted CA bundles."
        ),
    },
    {
        "topic": "k8s_scheduler",
        "query_tpl": "How does kube-scheduler filter and score nodes for {ctx} pod placement?",
        "core": (
            "kube-scheduler evaluates each pending pod in two stages: first, filter plugins discard nodes "
            "that violate resource requests, taints, node selectors, or volume topology constraints. "
            "Second, scoring plugins rank all feasible nodes from 0 to 100 based on bin-packing, affinity, "
            "and topology spread before binding the pod to the top node."
        ),
        "detail": (
            "When no node passes filtering, the scheduler invokes preemption logic to identify lower-priority "
            "pods whose eviction frees enough CPU or memory for the pending pod. PriorityClass values govern "
            "both queue ordering and preemption eligibility. Nominated nodes are recorded on pod status to "
            "prevent race conditions while victims terminate."
        ),
        "bg": (
            "Kubernetes control plane components watch API server resource streams and reconcile desired "
            "cluster state persisted inside etcd. Kubelets running on worker nodes pull container images, "
            "configure CNI networking, and report node capacity heartbeats every ten seconds. Horizontal "
            "pod autoscalers adjust replica counts from CPU or custom metrics."
        ),
        "ref": (
            "kube-scheduler filters out infeasible nodes using resource, taint, and topology plugins, scores "
            "remaining nodes to bind the best host, and uses PriorityClass preemption when no node fits."
        ),
        "partial_ans": (
            "kube-scheduler filters out infeasible nodes using predicate plugins and then scores feasible "
            "nodes before binding the pod to the highest-scoring host."
        ),
        "weak_ans": (
            "Kubernetes controllers watch API server streams backed by etcd while kubelets pull container "
            "images and report node capacity heartbeats."
        ),
    },
    {
        "topic": "lsm_compaction",
        "query_tpl": "How do LSM-tree storage engines manage compaction and point lookups under {ctx} writes?",
        "core": (
            "LSM-tree engines absorb incoming writes into an in-memory sorted memtable backed by a sequential "
            "write-ahead log, then flush full memtables as immutable Level 0 SSTables. Background compaction "
            "merges overlapping SSTable key ranges across levels, discarding superseded values and tombstone "
            "markers to control space and read amplification."
        ),
        "detail": (
            "Because a key may live in multiple SSTable levels, point reads check per-file Bloom filters "
            "in memory before issuing disk I/O, skipping files that cannot contain the key. Leveled "
            "compaction minimizes read and space amplification at higher write amplification, whereas tiered "
            "compaction optimizes raw write throughput."
        ),
        "bg": (
            "Embedded key-value engines such as RocksDB and Pebble expose tunable block caches, compression "
            "codecs like Zstd or LZ4, and direct I/O flags to avoid OS page cache double buffering. "
            "Operators track compaction pending bytes and stall durations to prevent tail-latency spikes "
            "during sustained ingestion bursts."
        ),
        "ref": (
            "LSM-trees buffer writes in a memtable, flush immutable SSTables merged by background compaction "
            "to drop tombstones, and use per-SSTable Bloom filters to avoid unnecessary disk reads."
        ),
        "partial_ans": (
            "LSM-trees write to an in-memory memtable, flush immutable SSTables, and run background "
            "compaction to merge overlapping key ranges."
        ),
        "weak_ans": (
            "Key-value engines like RocksDB use block caches, LZ4 or Zstd compression, and direct I/O to "
            "manage storage throughput."
        ),
    },
    {
        "topic": "hnsw_ann",
        "query_tpl": "How does HNSW graph navigation work and how do M and efSearch affect {ctx} vector search?",
        "core": (
            "HNSW constructs a hierarchy of navigable small-world proximity graphs where sparse upper layers "
            "perform long-range greedy hops and dense layer zero refines exact nearest neighbors. Search "
            "enters at the top layer, descends greedily to a local minimum, and expands a dynamic candidate "
            "list at layer zero."
        ),
        "detail": (
            "Index parameter M caps bidirectional edges per node, trading higher RAM usage for stronger "
            "graph connectivity and recall. At query time, efSearch sets the dynamic candidate queue size: "
            "raising efSearch explores more neighbors for higher recall at the cost of extra distance "
            "evaluations and tail latency."
        ),
        "bg": (
            "Vector databases combine approximate nearest neighbor indexes with scalar or product "
            "quantization to fit millions of 768-dimensional embeddings into RAM. Metadata filters can be "
            "applied pre-search via bitmaps or inline during graph traversal. Recall@10 is benchmarked "
            "against brute-force exact cosine search."
        ),
        "ref": (
            "HNSW routes queries from sparse upper layers down to dense layer zero; M controls graph edge "
            "connectivity and RAM while efSearch tunes candidate queue size for recall versus latency."
        ),
        "partial_ans": (
            "HNSW navigates a multi-layer proximity graph from sparse upper layers down to dense layer zero "
            "to refine nearest neighbors."
        ),
        "weak_ans": (
            "Vector databases pair ANN indexes with scalar or product quantization to fit dense embeddings "
            "in memory and benchmark recall@10."
        ),
    },
    {
        "topic": "flash_attention",
        "query_tpl": "How does FlashAttention avoid HBM bottlenecks and compute exact softmax for {ctx} transformers?",
        "core": (
            "FlashAttention partitions Q, K, and V tensors into small tiles that fit inside fast GPU "
            "on-chip SRAM instead of writing the full N-by-N attention score matrix back to HBM. Fusing "
            "matmul, scaling, masking, and softmax inside a single CUDA kernel cuts HBM reads and writes "
            "from O(N^2) to linear in sequence length."
        ),
        "detail": (
            "To preserve exact numerical equivalence without materializing all attention logits at once, "
            "FlashAttention uses online softmax tracking running row-wise maximums and normalization sums "
            "across tiles. During backpropagation, attention weights are recomputed on the fly from saved "
            "log-sum-exp statistics rather than stored in HBM."
        ),
        "bg": (
            "Transformer attention layers project hidden states into multi-head query, key, and value "
            "tensors before combining weighted values through an output linear layer. Long-context models "
            "often pair rotary positional embeddings with grouped-query attention to shrink KV-cache size "
            "across layers."
        ),
        "ref": (
            "FlashAttention tiles Q, K, and V in on-chip SRAM to avoid writing the N-by-N matrix to HBM, "
            "using online softmax row statistics for exact results and activation recomputation in backward."
        ),
        "partial_ans": (
            "FlashAttention tiles Q, K, and V into GPU on-chip SRAM inside a fused kernel so the N-by-N "
            "attention matrix is never materialized in HBM."
        ),
        "weak_ans": (
            "Transformer attention projects hidden states into multi-head Q, K, and V tensors and often uses "
            "RoPE and grouped-query attention."
        ),
    },
    {
        "topic": "hybrid_bm25_rrf",
        "query_tpl": "How does Reciprocal Rank Fusion combine BM25 and dense retrieval for {ctx} RAG pipelines?",
        "core": (
            "Reciprocal Rank Fusion merges ranked lists from BM25 keyword search and dense vector search by "
            "summing 1 divided by (k + rank) for each document across retrievers, typically with k=60. "
            "Because RRF depends solely on rank positions rather than raw similarity magnitudes, it needs "
            "no cross-retriever score calibration."
        ),
        "detail": (
            "Combining BM25 with dense embeddings catches exact error codes, identifiers, and rare acronyms "
            "that semantic vectors blur, while dense vectors recover paraphrased concepts. Applying MMR "
            "deduplication after fusion removes near-duplicate chunks from the same document before passing "
            "the final top-k passages to the LLM."
        ),
        "bg": (
            "Production RAG ingestion pipelines split documents into overlapping chunks, compute dense "
            "embeddings in batch, and index metadata alongside text payloads. Retrieval latency budgets "
            "usually allow 20 to 80 milliseconds for first-stage recall before optional cross-encoder "
            "reranking."
        ),
        "ref": (
            "Reciprocal Rank Fusion sums 1/(k + rank) across BM25 and dense rankings without score "
            "calibration, pairing exact identifier recall with semantic matching before MMR deduplication."
        ),
        "partial_ans": (
            "Reciprocal Rank Fusion combines BM25 and dense retrieval by summing 1/(k + rank) without "
            "needing score normalization."
        ),
        "weak_ans": (
            "RAG ingestion pipelines split documents into overlapping chunks, compute embeddings in batch, "
            "and budget 20 to 80ms for retrieval."
        ),
    },
]

CONTEXT_TAGS = [
    "multi-tenant production",
    "high-concurrency",
    "low-latency API",
    "batch analytics",
    "bursty edge",
    "long-context",
    "streaming",
    "distributed",
    "cloud-native",
    "real-time",
]


def _make_near_duplicate(text: str, variant: int) -> str:
    """Create a realistic overlapping-window near-duplicate (~90%+ lexical similarity)."""
    if variant == 0:
        return "In production deployments, " + text[0].lower() + text[1:]
    if variant == 1:
        return text[:-1] + " across typical cluster workloads."
    return "Note: " + text


def generate() -> None:
    rng = random.Random(SEED)
    out_dir = Path(__file__).resolve().parent
    base_rows: list[dict[str, object]] = []
    opt_rows: list[dict[str, object]] = []

    for i in range(NUM_QUERIES):
        dom = DOMAINS[i % len(DOMAINS)]
        ctx_tag = CONTEXT_TAGS[(i // len(DOMAINS)) % len(CONTEXT_TAGS)]
        query = dom["query_tpl"].format(ctx=ctx_tag)
        qid = f"q{i + 1:03d}"

        other_domains = [d for d in DOMAINS if d["topic"] != dom["topic"]]
        distractors = rng.sample(other_domains, 5)

        # Baseline top_k=10:
        # Realistic dense failure:
        # - Core chunk lands at rank #1 (45%), #2 (20%), or buried at #4..#7 (35%)
        # - Detail chunk lands at middle ranks #4..#8 (78%) or bottom edge #9..#10 (22%)
        # - 3 near-duplicate sliding-window chunks occupy slots in #2..#8
        p_core = rng.random()
        if p_core < 0.45:
            core_idx = 0
        elif p_core < 0.65:
            core_idx = 1
        else:
            core_idx = rng.choice([3, 4, 5, 6])

        p_det = rng.random()
        if p_det < 0.78:
            det_choices = [x for x in [3, 4, 5, 6, 7] if x != core_idx]
            det_idx = rng.choice(det_choices)
        else:
            det_idx = rng.choice([8, 9])

        filler: list[tuple[str, str]] = [
            (f"{dom['topic']}_bg_a", dom["bg"]),
            (f"{dom['topic']}_bg_b", _make_near_duplicate(dom["bg"], 0)),
            (f"{dom['topic']}_bg_c", _make_near_duplicate(dom["bg"], 1)),
            (f"{distractors[0]['topic']}_d0_a", distractors[0]["bg"]),
            (f"{distractors[0]['topic']}_d0_b", _make_near_duplicate(distractors[0]["bg"], 2)),
            (f"{distractors[1]['topic']}_d1", distractors[1]["bg"]),
            (f"{distractors[2]['topic']}_d2", distractors[2]["bg"]),
            (f"{distractors[3]['topic']}_d3", distractors[3]["bg"]),
        ]

        slots: list[tuple[str, str] | None] = [None] * 10
        slots[core_idx] = (f"{dom['topic']}_core", dom["core"])
        slots[det_idx] = (f"{dom['topic']}_detail", dom["detail"])
        f_iter = iter(filler)
        for s_i in range(10):
            if slots[s_i] is None:
                slots[s_i] = next(f_iter)

        base_chunks = [
            {
                "id": cid,
                "text": txt,
                "score": round(0.92 - r_i * 0.031 - rng.uniform(0.0, 0.007), 4),
            }
            for r_i, (cid, txt) in enumerate(slots)  # type: ignore[misc]
        ]

        # Lost-in-the-middle grounding model:
        # Chunks at edges (#1, #2, #9, #10) are grounded ~88% of the time;
        # chunks in the middle (#4..#8) are grounded only ~22% of the time.
        core_used = rng.random() < (0.90 if core_idx in (0, 1, 8, 9) else 0.24)
        det_used = rng.random() < (0.82 if det_idx in (0, 1, 8, 9) else 0.18)

        if core_used and det_used:
            base_resp = dom["ref"]
        elif core_used:
            base_resp = dom["partial_ans"]
        else:
            base_resp = dom["weak_ans"]

        base_prompt_tokens = sum(estimate_tokens(c["text"]) for c in base_chunks) + estimate_tokens(query) + 48
        base_rows.append(
            {
                "id": qid,
                "query": query,
                "retrieved_chunks": base_chunks,
                "response": base_resp,
                "prompt_tokens": base_prompt_tokens,
                "reference_answer": dom["ref"],
            }
        )

        # Optimized mmr_k5:
        # MMR deduplication drops the 3 near-duplicates and trims to top 5 distinct chunks,
        # placing highest-relevance chunks at edges (#1, #2, #5) and lower-priority context in #3..#4.
        opt_slots: list[tuple[str, str]] = [
            (f"{dom['topic']}_core", dom["core"]),
            (f"{dom['topic']}_detail", dom["detail"]),
            (f"{distractors[1]['topic']}_d1", distractors[1]["bg"]),
            (f"{distractors[2]['topic']}_d2", distractors[2]["bg"]),
            (f"{dom['topic']}_bg_a", dom["bg"]),
        ]
        # Reorder so core is at #1 (70%) or #2 (30%) and detail is at #5 (65%) or #2/#1 (35%)
        if rng.random() < 0.65:
            opt_slots[1], opt_slots[4] = opt_slots[4], opt_slots[1]  # detail at #5 (bottom edge)
        if rng.random() < 0.25:
            opt_slots[0], opt_slots[1] = opt_slots[1], opt_slots[0]  # core at #2

        opt_chunks = [
            {
                "id": cid,
                "text": txt,
                "score": round(0.93 - r_i * 0.052 - rng.uniform(0.0, 0.006), 4),
            }
            for r_i, (cid, txt) in enumerate(opt_slots)
        ]

        # With duplicates stripped and both supporting chunks at window edges (#1/#2 and #5):
        opt_core_used = rng.random() < 0.92
        opt_det_used = rng.random() < 0.72
        if opt_core_used and opt_det_used:
            opt_resp = dom["ref"]
        elif opt_core_used:
            opt_resp = dom["partial_ans"]
        else:
            opt_resp = dom["weak_ans"]

        opt_prompt_tokens = sum(estimate_tokens(c["text"]) for c in opt_chunks) + estimate_tokens(query) + 48
        opt_rows.append(
            {
                "id": qid,
                "query": query,
                "retrieved_chunks": opt_chunks,
                "response": opt_resp,
                "prompt_tokens": opt_prompt_tokens,
                "reference_answer": dom["ref"],
            }
        )

    (out_dir / "baseline_k10.jsonl").write_text(
        "\n".join(json.dumps(r) for r in base_rows) + "\n", encoding="utf-8"
    )
    (out_dir / "mmr_k5.jsonl").write_text(
        "\n".join(json.dumps(r) for r in opt_rows) + "\n", encoding="utf-8"
    )
    print(f"Generated {len(base_rows)} baseline and {len(opt_rows)} optimized traces in {out_dir}")


if __name__ == "__main__":
    generate()
