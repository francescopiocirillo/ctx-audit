"""Deterministic RAG context utilization and waste metrics."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math
import re
from typing import Callable

from ctx_audit.schema import TraceRecord

Scorer = Callable[[str, str], float]

_WORD_RE = re.compile(r"[a-z0-9]+")
_PUNCT_RE = re.compile(r"[^a-z0-9\s]+")
_ARTICLES_RE = re.compile(r"\b(a|an|the)\b")

_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "but", "by",
    "can", "did", "do", "does", "for", "from", "had", "has", "have", "how",
    "if", "in", "into", "is", "it", "its", "just", "more", "most", "no", "not",
    "of", "on", "only", "or", "our", "out", "over", "per", "so", "some", "such",
    "than", "that", "the", "their", "then", "there", "these", "they", "this",
    "those", "through", "to", "under", "up", "very", "via", "was", "we", "were",
    "what", "when", "where", "which", "while", "who", "why", "will", "with",
    "you", "your",
})


def _content_tokens(text: str) -> list[str]:
    return [tok for tok in _WORD_RE.findall(text.lower()) if tok not in _STOPWORDS and len(tok) > 1]


def _bigrams(tokens: list[str]) -> list[tuple[str, str]]:
    if len(tokens) < 2:
        return []
    return list(zip(tokens, tokens[1:]))


def _tfidf_vector(tokens: list[str], idf: dict[str, float]) -> dict[str, float]:
    if not tokens:
        return {}
    counts = Counter(tokens)
    total = float(len(tokens))
    return {tok: (cnt / total) * idf.get(tok, 1.0) for tok, cnt in counts.items()}


def _cosine_similarity(vec_a: dict[str, float], vec_b: dict[str, float]) -> float:
    if not vec_a or not vec_b:
        return 0.0
    if len(vec_a) > len(vec_b):
        vec_a, vec_b = vec_b, vec_a
    dot = sum(val * vec_b[k] for k, val in vec_a.items() if k in vec_b)
    if dot == 0.0:
        return 0.0
    norm_a = math.sqrt(sum(v * v for v in vec_a.values()))
    norm_b = math.sqrt(sum(v * v for v in vec_b.values()))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return min(1.0, dot / (norm_a * norm_b))


def _build_idf(token_lists: list[list[str]]) -> dict[str, float]:
    n_docs = len(token_lists)
    if n_docs == 0:
        return {}
    df: Counter[str] = Counter()
    for toks in token_lists:
        df.update(set(toks))
    return {tok: math.log((1.0 + n_docs) / (1.0 + freq)) + 1.0 for tok, freq in df.items()}


def chunk_similarity(text_a: str, text_b: str) -> float:
    """Compute deterministic lexical cosine similarity (unigrams + bigrams) in [0, 1]."""
    toks_a = _content_tokens(text_a)
    toks_b = _content_tokens(text_b)
    if not toks_a or not toks_b:
        return 0.0
    feats_a = toks_a + [f"{a}_{b}" for a, b in _bigrams(toks_a)]
    feats_b = toks_b + [f"{a}_{b}" for a, b in _bigrams(toks_b)]
    ca = Counter(feats_a)
    cb = Counter(feats_b)
    dot = sum(val * cb[k] for k, val in ca.items() if k in cb)
    if dot == 0:
        return 0.0
    na = math.sqrt(sum(v * v for v in ca.values()))
    nb = math.sqrt(sum(v * v for v in cb.values()))
    return min(1.0, dot / (na * nb))


_SENT_RE = re.compile(r"[.!?\n]+")


def _sliding_window_support(
    c_toks: list[str],
    r_weights: dict[str, float],
    win: int,
) -> float:
    """Compute max weighted response-token recall within any contiguous chunk window."""
    total_w = sum(r_weights.values())
    if total_w <= 0.0:
        return 0.0
    if len(c_toks) <= win:
        c_set = set(c_toks)
        return sum(w for tok, w in r_weights.items() if tok in c_set) / total_w

    counts: Counter[str] = Counter()
    cur_w = 0.0
    best_w = 0.0
    for i, tok in enumerate(c_toks):
        if tok in r_weights:
            if counts[tok] == 0:
                cur_w += r_weights[tok]
            counts[tok] += 1
        if i >= win:
            old = c_toks[i - win]
            if old in r_weights:
                counts[old] -= 1
                if counts[old] == 0:
                    cur_w -= r_weights[old]
        if cur_w > best_w:
            best_w = cur_w
    return best_w / total_w


def lexical_grounding_score(
    chunk_text: str,
    response_text: str,
    idf: dict[str, float] | None = None,
    *,
    query_text: str | None = None,
) -> float:
    """Score how strongly a chunk grounds answer-specific content in a response.

    Excludes query tokens so chunks that merely echo the user question are not
    credited, and uses a bounded sliding window instead of a full-chunk token set
    to prevent long boilerplate passages from inflating recall.
    """
    c_toks = _content_tokens(chunk_text)
    r_toks_all = _content_tokens(response_text)
    if not c_toks or not r_toks_all:
        return 0.0

    q_set = set(_content_tokens(query_text)) if query_text else set()
    r_novel = [tok for tok in r_toks_all if tok not in q_set]
    if not r_novel:
        return 0.0

    local_idf = idf if idf is not None else _build_idf([c_toks, r_novel])
    c_vec = _tfidf_vector(c_toks, local_idf)
    r_vec = _tfidf_vector(r_novel, local_idf)
    cos_sim = _cosine_similarity(c_vec, r_vec)

    win_full = max(40, min(120, len(r_novel) * 2))
    full_win_sup = _sliding_window_support(c_toks, r_vec, win_full)

    c_bi = set(_bigrams(c_toks))
    r_bi = [bg for bg in _bigrams(r_toks_all) if (bg[0] not in q_set or bg[1] not in q_set)]
    bi_support = (sum(1 for bg in r_bi if bg in c_bi) / len(r_bi)) if r_bi else 0.0

    # For multi-sentence answers, also score best sentence-level local grounding
    sents = [s.strip() for s in _SENT_RE.split(response_text) if s.strip()]
    best_sent_score = 0.0
    if len(sents) > 1:
        for sent in sents:
            s_all = _content_tokens(sent)
            s_nov = [tok for tok in s_all if tok not in q_set]
            if len(s_nov) < 4:
                continue
            s_vec = _tfidf_vector(s_nov, local_idf)
            s_win = _sliding_window_support(c_toks, s_vec, max(35, min(80, len(s_nov) * 2)))
            s_bi = [bg for bg in _bigrams(s_all) if (bg[0] not in q_set or bg[1] not in q_set)]
            s_bi_sup = (sum(1 for bg in s_bi if bg in c_bi) / len(s_bi)) if s_bi else 0.0
            cand = 0.45 * s_win + 0.55 * s_bi_sup
            if cand > best_sent_score:
                best_sent_score = cand

    base = 0.45 * cos_sim + 0.30 * full_win_sup + 0.25 * bi_support
    sent_blend = 0.35 * cos_sim + 0.40 * best_sent_score
    return max(0.0, min(1.0, max(base, sent_blend)))

def _normalize_answer(text: str) -> str:
    lowered = _PUNCT_RE.sub(" ", text.lower())
    no_articles = _ARTICLES_RE.sub(" ", lowered)
    return " ".join(no_articles.split())


def answer_exact_match(prediction: str, reference: str) -> float:
    return 1.0 if _normalize_answer(prediction) == _normalize_answer(reference) else 0.0


def answer_token_f1(prediction: str, reference: str) -> float:
    pred_toks = _normalize_answer(prediction).split()
    ref_toks = _normalize_answer(reference).split()
    if not pred_toks and not ref_toks:
        return 1.0
    if not pred_toks or not ref_toks:
        return 0.0
    common = Counter(pred_toks) & Counter(ref_toks)
    n_same = sum(common.values())
    if n_same == 0:
        return 0.0
    precision = n_same / len(pred_toks)
    recall = n_same / len(ref_toks)
    return 2.0 * precision * recall / (precision + recall)


@dataclass(frozen=True)
class ChunkAudit:
    rank: int
    chunk_id: str
    tokens: int
    grounding_score: float
    utilized: bool
    duplicate_of_rank: int | None
    max_prior_similarity: float


@dataclass(frozen=True)
class TraceAudit:
    trace_id: str | None
    num_chunks: int
    utilized_chunks: int
    duplicate_chunks: int
    context_tokens: int
    wasted_tokens: int
    duplicate_tokens: int
    prompt_tokens: int
    chunks: list[ChunkAudit]
    exact_match: float | None = None
    token_f1: float | None = None

    @property
    def cur(self) -> float:
        return (self.utilized_chunks / self.num_chunks) if self.num_chunks else 0.0

    @property
    def cwr(self) -> float:
        return (self.wasted_tokens / self.context_tokens) if self.context_tokens else 0.0


@dataclass(frozen=True)
class AuditReport:
    num_traces: int
    total_chunks: int
    utilized_chunks: int
    duplicate_chunks: int
    chunk_utilization_rate: float
    duplicate_chunk_rate: float
    context_waste_ratio: float
    duplicate_token_ratio: float
    unused_token_ratio: float
    mean_chunks_per_trace: float
    mean_context_tokens: float
    mean_wasted_tokens: float
    mean_prompt_tokens: float
    projected_wasted_tokens_per_10k: int
    position_drop_curve: dict[int, float]
    position_counts: dict[int, int]
    mean_exact_match: float | None
    mean_token_f1: float | None
    evaluated_answers: int
    dup_threshold: float
    util_threshold: float
    traces: list[TraceAudit]

    def to_dict(self) -> dict[str, object]:
        return {
            "num_traces": self.num_traces,
            "total_chunks": self.total_chunks,
            "utilized_chunks": self.utilized_chunks,
            "duplicate_chunks": self.duplicate_chunks,
            "chunk_utilization_rate": round(self.chunk_utilization_rate, 6),
            "duplicate_chunk_rate": round(self.duplicate_chunk_rate, 6),
            "context_waste_ratio": round(self.context_waste_ratio, 6),
            "duplicate_token_ratio": round(self.duplicate_token_ratio, 6),
            "unused_token_ratio": round(self.unused_token_ratio, 6),
            "mean_chunks_per_trace": round(self.mean_chunks_per_trace, 3),
            "mean_context_tokens": round(self.mean_context_tokens, 2),
            "mean_wasted_tokens": round(self.mean_wasted_tokens, 2),
            "mean_prompt_tokens": round(self.mean_prompt_tokens, 2),
            "projected_wasted_tokens_per_10k": self.projected_wasted_tokens_per_10k,
            "position_drop_curve": {
                str(k): round(v, 6) for k, v in sorted(self.position_drop_curve.items())
            },
            "mean_exact_match": (
                round(self.mean_exact_match, 6) if self.mean_exact_match is not None else None
            ),
            "mean_token_f1": (
                round(self.mean_token_f1, 6) if self.mean_token_f1 is not None else None
            ),
            "evaluated_answers": self.evaluated_answers,
            "dup_threshold": self.dup_threshold,
            "util_threshold": self.util_threshold,
        }


def audit_traces(
    records: list[TraceRecord],
    *,
    dup_threshold: float = 0.85,
    util_threshold: float = 0.20,
    scorer: Scorer | None = None,
) -> AuditReport:
    """Audit a list of RAG traces and aggregate deterministic context metrics."""
    if not records:
        raise ValueError("Cannot audit an empty list of traces")
    if not (0.0 < dup_threshold <= 1.0):
        raise ValueError("dup_threshold must be in (0.0, 1.0]")
    if not (0.0 <= util_threshold <= 1.0):
        raise ValueError("util_threshold must be in [0.0, 1.0]")

    trace_audits: list[TraceAudit] = []
    pos_used: Counter[int] = Counter()
    pos_total: Counter[int] = Counter()

    total_chunks = 0
    total_utilized = 0
    total_duplicates = 0
    total_ctx_tokens = 0
    total_wasted_tokens = 0
    total_dup_tokens = 0
    total_prompt_tokens = 0
    em_scores: list[float] = []
    f1_scores: list[float] = []

    for rec in records:
        all_toks = [_content_tokens(c.text) for c in rec.retrieved_chunks] + [
            _content_tokens(rec.response)
        ]
        idf = _build_idf(all_toks)

        chunk_audits: list[ChunkAudit] = []
        t_utilized = 0
        t_dups = 0
        t_ctx_tokens = 0
        t_wasted = 0
        t_dup_tokens = 0

        for idx, chunk in enumerate(rec.retrieved_chunks):
            rank = idx + 1
            tokens = chunk.token_count
            t_ctx_tokens += tokens

            max_sim = 0.0
            dup_of: int | None = None
            for prev_idx in range(idx):
                sim = chunk_similarity(chunk.text, rec.retrieved_chunks[prev_idx].text)
                if sim > max_sim:
                    max_sim = sim
                    if sim >= dup_threshold and dup_of is None:
                        dup_of = prev_idx + 1

            is_dup = dup_of is not None
            if scorer is not None:
                g_score = max(0.0, min(1.0, float(scorer(chunk.text, rec.response))))
            else:
                g_score = lexical_grounding_score(chunk.text, rec.response, idf=idf, query_text=rec.query)

            is_used = (not is_dup) and (g_score >= util_threshold)

            pos_total[rank] += 1
            if is_used:
                pos_used[rank] += 1
                t_utilized += 1
            else:
                t_wasted += tokens
            if is_dup:
                t_dups += 1
                t_dup_tokens += tokens

            chunk_audits.append(
                ChunkAudit(
                    rank=rank,
                    chunk_id=chunk.id,
                    tokens=tokens,
                    grounding_score=g_score,
                    utilized=is_used,
                    duplicate_of_rank=dup_of,
                    max_prior_similarity=max_sim,
                )
            )

        em_val: float | None = None
        f1_val: float | None = None
        if rec.reference_answer is not None:
            em_val = answer_exact_match(rec.response, rec.reference_answer)
            f1_val = answer_token_f1(rec.response, rec.reference_answer)
            em_scores.append(em_val)
            f1_scores.append(f1_val)

        p_tokens = rec.resolved_prompt_tokens
        trace_audits.append(
            TraceAudit(
                trace_id=rec.id,
                num_chunks=len(rec.retrieved_chunks),
                utilized_chunks=t_utilized,
                duplicate_chunks=t_dups,
                context_tokens=t_ctx_tokens,
                wasted_tokens=t_wasted,
                duplicate_tokens=t_dup_tokens,
                prompt_tokens=p_tokens,
                chunks=chunk_audits,
                exact_match=em_val,
                token_f1=f1_val,
            )
        )

        total_chunks += len(rec.retrieved_chunks)
        total_utilized += t_utilized
        total_duplicates += t_dups
        total_ctx_tokens += t_ctx_tokens
        total_wasted_tokens += t_wasted
        total_dup_tokens += t_dup_tokens
        total_prompt_tokens += p_tokens

    n_traces = len(records)
    cur = (total_utilized / total_chunks) if total_chunks else 0.0
    dup_rate = (total_duplicates / total_chunks) if total_chunks else 0.0
    cwr = (total_wasted_tokens / total_ctx_tokens) if total_ctx_tokens else 0.0
    dup_tok_ratio = (total_dup_tokens / total_ctx_tokens) if total_ctx_tokens else 0.0
    unused_tok_ratio = max(0.0, cwr - dup_tok_ratio)
    pos_curve = {r: (pos_used[r] / pos_total[r]) for r in sorted(pos_total)}

    return AuditReport(
        num_traces=n_traces,
        total_chunks=total_chunks,
        utilized_chunks=total_utilized,
        duplicate_chunks=total_duplicates,
        chunk_utilization_rate=cur,
        duplicate_chunk_rate=dup_rate,
        context_waste_ratio=cwr,
        duplicate_token_ratio=dup_tok_ratio,
        unused_token_ratio=unused_tok_ratio,
        mean_chunks_per_trace=total_chunks / n_traces,
        mean_context_tokens=total_ctx_tokens / n_traces,
        mean_wasted_tokens=total_wasted_tokens / n_traces,
        mean_prompt_tokens=total_prompt_tokens / n_traces,
        projected_wasted_tokens_per_10k=int(round((total_wasted_tokens / n_traces) * 10_000)),
        position_drop_curve=pos_curve,
        position_counts=dict(sorted(pos_total.items())),
        mean_exact_match=(sum(em_scores) / len(em_scores)) if em_scores else None,
        mean_token_f1=(sum(f1_scores) / len(f1_scores)) if f1_scores else None,
        evaluated_answers=len(f1_scores),
        dup_threshold=dup_threshold,
        util_threshold=util_threshold,
        traces=trace_audits,
    )
