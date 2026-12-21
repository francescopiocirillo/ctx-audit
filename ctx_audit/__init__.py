"""ctx-audit: deterministic RAG context utilization and waste auditing."""

from ctx_audit.diff import DiffReport, diff_reports, format_diff_text, format_report_text, render_html_diff
from ctx_audit.metrics import AuditReport, TraceAudit, audit_traces
from ctx_audit.schema import RetrievedChunk, TraceRecord, estimate_tokens, load_traces

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "AuditReport",
    "DiffReport",
    "RetrievedChunk",
    "TraceAudit",
    "TraceRecord",
    "audit_traces",
    "diff_reports",
    "estimate_tokens",
    "format_diff_text",
    "format_report_text",
    "load_traces",
    "render_html_diff",
]
