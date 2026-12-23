"""Comprehensive test suite for ctx-audit."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ctx_audit.cli import main
from ctx_audit.diff import diff_reports, format_diff_text, format_report_text, render_html_diff
from ctx_audit.metrics import (
    answer_exact_match,
    answer_token_f1,
    audit_traces,
    chunk_similarity,
    lexical_grounding_score,
)
from ctx_audit.schema import RetrievedChunk, TraceRecord, estimate_tokens, load_traces


def _write_jsonl(path: Path, rows: list[dict[str, object]]) -> Path:
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


def test_schema_load_and_validation(tmp_path: Path) -> None:
    valid = _write_jsonl(
        tmp_path / "valid.jsonl",
        [
            {
                "id": "q1",
                "query": "How does PagedAttention reduce KV cache fragmentation?",
                "retrieved_chunks": [
                    {"id": "c1", "text": "PagedAttention partitions KV cache into fixed-size blocks.", "score": 0.91},
                    {"id": "c2", "text": "PostgreSQL VACUUM reclaims dead tuples from heap pages.", "score": 0.42},
                ],
                "response": "PagedAttention partitions the KV cache into fixed-size blocks to eliminate fragmentation.",
                "prompt_tokens": 120,
                "reference_answer": "PagedAttention partitions the KV cache into fixed-size blocks.",
            }
        ],
    )
    traces = load_traces(valid)
    assert len(traces) == 1
    assert traces[0].resolved_prompt_tokens == 120
    assert traces[0].retrieved_chunks[0].token_count > 0

    with pytest.raises(FileNotFoundError):
        load_traces(tmp_path / "missing.jsonl")

    bad_json = tmp_path / "bad.jsonl"
    bad_json.write_text("{not json}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid JSON"):
        load_traces(bad_json)

    missing_query = _write_jsonl(
        tmp_path / "no_query.jsonl",
        [{"query": "", "retrieved_chunks": [], "response": "ok"}],
    )
    with pytest.raises(ValueError, match="non-empty string"):
        load_traces(missing_query)

    empty_file = tmp_path / "empty.jsonl"
    empty_file.write_text("\n  \n", encoding="utf-8")
    with pytest.raises(ValueError, match="no trace records"):
        load_traces(empty_file)


def test_resolved_prompt_tokens_fallback() -> None:
    rec = TraceRecord(
        query="What is Raft leader election timeout?",
        retrieved_chunks=[RetrievedChunk(id="c1", text="Raft uses randomized election timeouts between 150ms and 300ms.")],
        response="Between 150ms and 300ms.",
    )
    expected = rec.retrieved_chunks[0].token_count + estimate_tokens(rec.query) + 32
    assert rec.resolved_prompt_tokens == expected


def test_duplicate_detection_and_cwr() -> None:
    base_text = (
        "Kubernetes kube-scheduler filters nodes using predicates and ranks feasible nodes "
        "with scoring plugins before binding the pod to the highest-scoring node."
    )
    near_dup = (
        "Kubernetes kube-scheduler filters nodes using predicates and ranks feasible nodes "
        "with scoring plugins before binding a pod to the highest-scoring node."
    )
    distractor = "HTTP/2 multiplexes concurrent streams over a single TCP connection using binary frames."

    assert chunk_similarity(base_text, near_dup) >= 0.85
    assert chunk_similarity(base_text, distractor) < 0.20

    rec = TraceRecord(
        query="How does kube-scheduler pick a node?",
        retrieved_chunks=[
            RetrievedChunk(id="c1", text=base_text, score=0.92),
            RetrievedChunk(id="c2", text=near_dup, score=0.90),
            RetrievedChunk(id="c3", text=distractor, score=0.45),
        ],
        response="kube-scheduler filters nodes with predicates, ranks feasible nodes with scoring plugins, and binds the pod.",
    )
    rep = audit_traces([rec], dup_threshold=0.85, util_threshold=0.18)
    assert rep.total_chunks == 3
    assert rep.duplicate_chunks == 1
    assert rep.utilized_chunks == 1
    assert pytest.approx(rep.chunk_utilization_rate, rel=1e-3) == 1.0 / 3.0
    assert rep.position_drop_curve == {1: 1.0, 2: 0.0, 3: 0.0}
    assert rep.context_waste_ratio > 0.5
    assert rep.duplicate_token_ratio > 0.25


def test_position_drop_curve_and_custom_scorer() -> None:
    traces = [
        TraceRecord(
            query="q",
            retrieved_chunks=[
                RetrievedChunk(id="a", text="alpha zebra one"),
                RetrievedChunk(id="b", text="beta distractor two"),
                RetrievedChunk(id="c", text="gamma quartz three"),
            ],
            response="alpha zebra one",
        ),
        TraceRecord(
            query="q2",
            retrieved_chunks=[
                RetrievedChunk(id="a", text="alpha zebra one"),
                RetrievedChunk(id="b", text="beta distractor two"),
                RetrievedChunk(id="c", text="gamma quartz three"),
            ],
            response="gamma quartz three",
        ),
    ]
    rep = audit_traces(traces, util_threshold=0.18)
    assert rep.position_drop_curve[1] == 0.5
    assert rep.position_drop_curve[2] == 0.0
    assert rep.position_drop_curve[3] == 0.5

    # Custom scorer hook overrides default lexical scorer
    always_high = audit_traces(traces, util_threshold=0.5, scorer=lambda _c, _r: 0.9)
    assert always_high.chunk_utilization_rate == 1.0
    assert always_high.context_waste_ratio == 0.0


def test_answer_em_and_f1() -> None:
    assert answer_exact_match("The TLS 1.3 handshake takes 1 RTT.", "tls 1 3 handshake takes 1 rtt") == 1.0
    assert answer_exact_match("2 RTT", "1 RTT") == 0.0
    f1 = answer_token_f1("TLS 1.3 handshake uses one round trip", "TLS 1.3 handshake uses 1 RTT")
    assert 0.5 < f1 < 0.8
    assert lexical_grounding_score("Redis RDB snapshots fork the process.", "unrelated text") == 0.0


def test_diff_html_export_and_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    c_gold = "Linux epoll uses a red-black tree to track monitored file descriptors and a ready list for O(1) event delivery."
    c_dup = "Linux epoll uses a red-black tree to track monitored file descriptors and a ready list for O(1) event notification."
    c_noise = "LSM-trees buffer writes in a memtable before flushing immutable SSTables to disk."

    base_path = _write_jsonl(
        tmp_path / "base.jsonl",
        [
            {
                "query": "How does Linux epoll track descriptors?",
                "retrieved_chunks": [
                    {"id": "c1", "text": c_noise, "score": 0.80},
                    {"id": "c2", "text": c_noise + " Compaction merges SSTables.", "score": 0.79},
                    {"id": "c3", "text": c_gold, "score": 0.77},
                    {"id": "c4", "text": c_dup, "score": 0.76},
                ],
                "response": "epoll uses a red-black tree for monitored descriptors and a ready list.",
                "prompt_tokens": 240,
                "reference_answer": "epoll uses a red-black tree and a ready list.",
            }
        ],
    )
    opt_path = _write_jsonl(
        tmp_path / "opt.jsonl",
        [
            {
                "query": "How does Linux epoll track descriptors?",
                "retrieved_chunks": [
                    {"id": "c3", "text": c_gold, "score": 0.91},
                    {"id": "c1", "text": c_noise, "score": 0.55},
                ],
                "response": "epoll uses a red-black tree and a ready list.",
                "prompt_tokens": 130,
                "reference_answer": "epoll uses a red-black tree and a ready list.",
            }
        ],
    )

    out_html = tmp_path / "report.html"
    assert main(["report", str(base_path)]) == 0
    rep_out = capsys.readouterr().out
    assert "Chunk Utilization Rate (CUR)" in rep_out

    assert main(["diff", str(base_path), str(opt_path), "--out", str(out_html)]) == 0
    diff_out = capsys.readouterr().out
    assert "ctx-audit diff:" in diff_out
    assert out_html.is_file()
    html_text = out_html.read_text(encoding="utf-8")
    assert "<svg" in html_text
    assert "http://" not in html_text and "https://" not in html_text

    assert main(["diff", str(base_path), str(opt_path), "--json"]) == 0
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["deltas"]["prompt_tokens_reduction_pct"] > 40.0
    assert parsed["deltas"]["cur_delta_pp"] > 0.0

    # Verify formatting helpers directly
    base_rep = audit_traces(load_traces(base_path))
    opt_rep = audit_traces(load_traces(opt_path))
    d = diff_reports(base_rep, opt_rep)
    assert "Position Drop Curve" in format_report_text(base_rep)
    assert "Projected prompt token savings" in format_diff_text(d)
    assert "Metric Comparison" in render_html_diff(d)

    # Error exit code on missing file
    assert main(["report", str(tmp_path / "nope.jsonl")]) == 2


def test_audit_validation_errors_and_report_json(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(ValueError, match="empty"):
        audit_traces([])

    rec = TraceRecord(
        query="q",
        retrieved_chunks=[RetrievedChunk(id="c1", text="alpha beta gamma")],
        response="alpha beta gamma",
    )
    with pytest.raises(ValueError, match="dup_threshold"):
        audit_traces([rec], dup_threshold=0.0)
    with pytest.raises(ValueError, match="util_threshold"):
        audit_traces([rec], util_threshold=1.5)

    p = _write_jsonl(
        tmp_path / "single.jsonl",
        [
            {
                "query": "q",
                "retrieved_chunks": [{"id": "c1", "text": "alpha beta gamma"}],
                "response": "alpha beta gamma",
            }
        ],
    )
    assert main(["report", str(p), "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["num_traces"] == 1
    assert data["chunk_utilization_rate"] == 1.0
    assert data["context_waste_ratio"] == 0.0


def test_query_echo_chunk_not_marked_utilized() -> None:
    query = "How do COBOL copybooks work in IBM WebSphere Transformation Extender?"
    echo_chunk = "COBOL copybooks in IBM WebSphere Transformation Extender are discussed in this overview."
    answer_chunk = (
        "Import the copybook with the Type Tree Maker utility using fixed-length EBCDIC "
        "record layouts and explicit PIC clause alignments."
    )
    response = (
        "In IBM WebSphere Transformation Extender, COBOL copybooks are imported via the "
        "Type Tree Maker utility using fixed-length EBCDIC record layouts and explicit PIC alignments."
    )
    assert lexical_grounding_score(echo_chunk, response, query_text=query) == 0.0
    assert lexical_grounding_score(answer_chunk, response, query_text=query) >= 0.20

    rec = TraceRecord(
        query=query,
        retrieved_chunks=[
            RetrievedChunk(id="echo", text=echo_chunk),
            RetrievedChunk(id="gold", text=answer_chunk),
        ],
        response=response,
    )
    rep = audit_traces([rec])
    assert rep.traces[0].chunks[0].utilized is False
    assert rep.traces[0].chunks[1].utilized is True


def test_long_boilerplate_chunk_not_falsely_utilized() -> None:
    query = "What causes Kafka consumer group rebalancing storms?"
    boilerplate_sentences = [
        "Enterprise platform administration guide section covering general cluster configuration and standard logging defaults.",
        "Operators should verify network firewall rules, certificate expiration dates, disk mount quotas, and backup schedules.",
        "Monitoring dashboards track CPU load, heap allocation, socket counts, thread pools, and garbage collection pauses.",
        "Release notes document minor CLI flag renames, packaging checksums, container image tags, and upgrade checklists.",
    ]
    # 500+ words of unrelated boilerplate with a couple of scattered incidental words
    long_boilerplate = " ".join(boilerplate_sentences * 14) + " timeout interval session."
    grounded_chunk = (
        "Rebalancing storms happen when slow message processing exceeds max.poll.interval.ms, "
        "triggering the group coordinator to evict the consumer and revoke partition assignments."
    )
    response = (
        "Rebalancing storms occur when slow message processing exceeds max.poll.interval.ms, "
        "causing the group coordinator to evict the consumer and revoke partition assignments."
    )
    rec = TraceRecord(
        query=query,
        retrieved_chunks=[
            RetrievedChunk(id="boilerplate", text=long_boilerplate),
            RetrievedChunk(id="grounded", text=grounded_chunk),
        ],
        response=response,
    )
    rep = audit_traces([rec])
    assert rep.traces[0].chunks[0].utilized is False
    assert rep.traces[0].chunks[1].utilized is True


def test_multi_sentence_response_grounds_distinct_chunks() -> None:
    query = "Compare B-trees and LSM-trees for database storage."
    c1 = "B-trees update fixed-size 8KB pages in place on disk, providing predictable point-lookup latency."
    c2 = "LSM-trees append writes sequentially into an in-memory memtable and flush immutable SSTables."
    c3 = "DNS resolvers cache AAAA records according to the authoritative TTL header."
    response = (
        "B-trees update fixed-size 8KB pages in place on disk for predictable point-lookup latency. "
        "LSM-trees append writes sequentially into an in-memory memtable and flush immutable SSTables."
    )
    rec = TraceRecord(
        query=query,
        retrieved_chunks=[
            RetrievedChunk(id="c1", text=c1),
            RetrievedChunk(id="c2", text=c2),
            RetrievedChunk(id="c3", text=c3),
        ],
        response=response,
    )
    rep = audit_traces([rec])
    assert [c.utilized for c in rep.traces[0].chunks] == [True, True, False]
