"""JSONL trace schema and loader for ctx-audit."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]")


def estimate_tokens(text: str) -> int:
    """Estimate BPE-like token count deterministically without external tokenizers."""
    if not text or not text.strip():
        return 0
    pieces = _TOKEN_RE.findall(text)
    return max(1, int(round(len(pieces) * 1.15)))


@dataclass(frozen=True)
class RetrievedChunk:
    id: str
    text: str
    score: float | None = None

    @property
    def token_count(self) -> int:
        return estimate_tokens(self.text)


@dataclass(frozen=True)
class TraceRecord:
    query: str
    retrieved_chunks: list[RetrievedChunk]
    response: str
    prompt_tokens: int | None = None
    reference_answer: str | None = None
    id: str | None = None

    @property
    def resolved_prompt_tokens(self) -> int:
        if self.prompt_tokens is not None:
            return self.prompt_tokens
        chunk_tokens = sum(c.token_count for c in self.retrieved_chunks)
        return chunk_tokens + estimate_tokens(self.query) + 32


def load_traces(path: str | Path) -> list[TraceRecord]:
    """Load and validate RAG traces from a JSONL file."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Trace file not found: {file_path}")

    records: list[TraceRecord] = []
    with file_path.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{file_path}:{line_no}: invalid JSON ({exc})") from exc

            if not isinstance(obj, dict):
                raise ValueError(f"{file_path}:{line_no}: expected JSON object")

            query = obj.get("query")
            response = obj.get("response")
            raw_chunks = obj.get("retrieved_chunks")

            if not isinstance(query, str) or not query.strip():
                raise ValueError(f"{file_path}:{line_no}: 'query' must be a non-empty string")
            if not isinstance(response, str):
                raise ValueError(f"{file_path}:{line_no}: 'response' must be a string")
            if not isinstance(raw_chunks, list):
                raise ValueError(f"{file_path}:{line_no}: 'retrieved_chunks' must be a list")

            chunks: list[RetrievedChunk] = []
            for idx, item in enumerate(raw_chunks):
                if not isinstance(item, dict):
                    raise ValueError(
                        f"{file_path}:{line_no}: retrieved_chunks[{idx}] must be an object"
                    )
                cid = item.get("id")
                ctext = item.get("text")
                cscore = item.get("score")
                if not isinstance(cid, str) or not cid.strip():
                    raise ValueError(
                        f"{file_path}:{line_no}: retrieved_chunks[{idx}].id must be a non-empty string"
                    )
                if not isinstance(ctext, str):
                    raise ValueError(
                        f"{file_path}:{line_no}: retrieved_chunks[{idx}].text must be a string"
                    )
                if cscore is not None and not isinstance(cscore, (int, float)):
                    raise ValueError(
                        f"{file_path}:{line_no}: retrieved_chunks[{idx}].score must be numeric"
                    )
                chunks.append(
                    RetrievedChunk(
                        id=cid,
                        text=ctext,
                        score=float(cscore) if cscore is not None else None,
                    )
                )

            prompt_tokens = obj.get("prompt_tokens")
            if prompt_tokens is not None:
                if not isinstance(prompt_tokens, int) or prompt_tokens < 0:
                    raise ValueError(
                        f"{file_path}:{line_no}: 'prompt_tokens' must be a non-negative integer"
                    )

            ref_answer = obj.get("reference_answer")
            if ref_answer is not None and not isinstance(ref_answer, str):
                raise ValueError(
                    f"{file_path}:{line_no}: 'reference_answer' must be a string when present"
                )

            trace_id = obj.get("id")
            if trace_id is not None and not isinstance(trace_id, str):
                trace_id = str(trace_id)

            records.append(
                TraceRecord(
                    query=query,
                    retrieved_chunks=chunks,
                    response=response,
                    prompt_tokens=prompt_tokens,
                    reference_answer=ref_answer,
                    id=trace_id,
                )
            )

    if not records:
        raise ValueError(f"{file_path}: file contains no trace records")
    return records
