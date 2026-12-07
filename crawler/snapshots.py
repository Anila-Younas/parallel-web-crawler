"""Snapshot storage, normalized hashing, change detection, and diffing helpers.

Architectural rule:
    Only the main thread reads or writes snapshot files and changes.csv.
    Workers receive immutable SnapshotHint objects as read-only inputs.
"""

from __future__ import annotations

import csv
import difflib
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

# Patterns stripped before computing content_hash so dynamic noise does not
# trigger false change alerts.
_ISO_TIMESTAMP_RE = re.compile(
    r"\b\d{4}-\d{2}-\d{2}[T\s]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?\b",
    re.IGNORECASE,
)
_NUMERIC_DATE_RE = re.compile(
    r"\b(?:\d{4}[-/]\d{1,2}[-/]\d{1,2}|\d{1,2}[-/]\d{1,2}[-/]\d{2,4})\b"
)
_NAMED_DATE_RE = re.compile(
    r"\b(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
    r"\s+\d{1,2}(?:st|nd|rd|th)?(?:,\s*\d{4})?\b",
    re.IGNORECASE,
)
_TIME_RE = re.compile(
    r"\b\d{1,2}:\d{2}(?::\d{2})?(?:\s*(?:AM|PM|UTC|GMT))?\b", re.IGNORECASE
)
_TOKEN_KV_RE = re.compile(
    r"\b(?:nonce|csrf(?:_?token)?|xsrf(?:_?token)?|session(?:_?id)?|sid|"
    r"phpsessid|jsessionid|request_?id|trace_?id|token)\s*[:=]\s*[\w\-./+=]+",
    re.IGNORECASE,
)
_COUNTER_KV_RE = re.compile(
    r"\b(?:views|visitors|visits|hits|online|counter|count)\s*[:=]\s*\d+\b",
    re.IGNORECASE,
)
_LONG_HEX_RE = re.compile(r"\b[0-9a-f]{24,}\b", re.IGNORECASE)

CHANGES_FIELDNAMES: tuple[str, ...] = (
    "id",
    "url",
    "change_status",
    "previous_hash",
    "current_hash",
    "added_lines",
    "removed_lines",
    "etag",
    "last_modified",
    "volatile",
    "error",
)


def normalize_text_for_hash(text: str) -> str:
    """Strip timestamps, dates, times, nonces/CSRF tokens, session IDs, and counters."""
    cleaned = _ISO_TIMESTAMP_RE.sub(" ", text)
    cleaned = _NUMERIC_DATE_RE.sub(" ", cleaned)
    cleaned = _NAMED_DATE_RE.sub(" ", cleaned)
    cleaned = _TIME_RE.sub(" ", cleaned)
    cleaned = _TOKEN_KV_RE.sub(" ", cleaned)
    cleaned = _COUNTER_KV_RE.sub(" ", cleaned)
    cleaned = _LONG_HEX_RE.sub(" ", cleaned)
    return " ".join(cleaned.split())


def compute_normalized_hash(text: str) -> str:
    """Return SHA-256 hex digest of noise-normalized visible text."""
    normalized = normalize_text_for_hash(text)
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class SnapshotHint:
    """Immutable snapshot metadata passed from the main thread to a worker."""

    url: str
    content_hash: str
    etag: str = ""
    last_modified: str = ""
    page_size_bytes: int = 0
    text: str = ""
    title: str = ""
    link_count: int = 0
    word_count: int = 0
    final_url: str = ""
    content_type: str = ""
    meta_description: str = ""
    canonical_url: str = ""
    html_lang: str = ""
    page_type: str = "static"


def snapshot_file_for_url(snapshot_dir: Path, url: str) -> Path:
    """Return deterministic snapshot JSON path for a URL."""
    key = hashlib.sha256(url.encode("utf-8")).hexdigest()
    return snapshot_dir / f"{key}.json"


def load_snapshot_hints(
    snapshot_dir: str | Path,
    urls: Sequence[str],
) -> dict[str, SnapshotHint]:
    """Load previous snapshot hints on the main thread for the requested URLs."""
    directory = Path(snapshot_dir)
    hints: dict[str, SnapshotHint] = {}
    if not directory.exists():
        return hints

    for url in urls:
        if url in hints:
            continue
        snap_path = snapshot_file_for_url(directory, url)
        if not snap_path.is_file():
            continue
        try:
            payload = json.loads(snap_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        hints[url] = SnapshotHint(
            url=str(payload.get("url", url)),
            content_hash=str(payload.get("content_hash", "")),
            etag=str(payload.get("etag", "")),
            last_modified=str(payload.get("last_modified", "")),
            page_size_bytes=int(payload.get("page_size_bytes", 0) or 0),
            text=str(payload.get("text", "")),
            title=str(payload.get("title", "")),
            link_count=int(payload.get("link_count", 0) or 0),
            word_count=int(payload.get("word_count", 0) or 0),
            final_url=str(payload.get("final_url", "")),
            content_type=str(payload.get("content_type", "")),
            meta_description=str(payload.get("meta_description", "")),
            canonical_url=str(payload.get("canonical_url", "")),
            html_lang=str(payload.get("html_lang", "")),
            page_type=str(payload.get("page_type", "static")),
        )
    return hints


def _text_to_diff_lines(text: str) -> list[str]:
    """Split normalized text into readable sentence/clause lines for difflib."""
    if not text:
        return []
    parts = re.split(r"(?<=[.!?])\s+|\n+", text.strip())
    return [p for p in parts if p]


def compute_line_diff_counts(old_text: str, new_text: str) -> tuple[int, int]:
    """Return (added_lines, removed_lines) between two normalized page texts."""
    old_norm = normalize_text_for_hash(old_text)
    new_norm = normalize_text_for_hash(new_text)
    if old_norm == new_norm:
        return 0, 0

    old_lines = _text_to_diff_lines(old_norm)
    new_lines = _text_to_diff_lines(new_norm)
    added = 0
    removed = 0
    for line in difflib.unified_diff(old_lines, new_lines, lineterm=""):
        if line.startswith(("+++", "---", "@@")):
            continue
        if line.startswith("+"):
            added += 1
        elif line.startswith("-"):
            removed += 1
    return added, removed


def evaluate_and_update_snapshots(
    results: Sequence[Any],
    *,
    previous_hints: dict[str, SnapshotHint],
    snapshot_dir: str | Path | None = None,
    changes_csv_path: str | Path | None = None,
) -> tuple[list[Any], dict[str, int]]:
    """Compute change_status for each result, optionally write changes.csv and snapshots.

    Must only be called on the main thread. Returns (updated_results, summary_counts).
    """
    from dataclasses import replace

    snap_path = Path(snapshot_dir) if snapshot_dir is not None else None
    if snap_path is not None:
        snap_path.mkdir(parents=True, exist_ok=True)

    updated_results: list[Any] = []
    change_rows: list[dict[str, object]] = []
    counts = {
        "total": len(results),
        "new": 0,
        "unchanged": 0,
        "changed": 0,
        "volatile": 0,
        "failed": 0,
    }

    for record in results:
        prev = previous_hints.get(record.url)
        if record.error:
            change_status = "failed"
            added, removed = 0, 0
            counts["failed"] += 1
        elif prev is None:
            change_status = "new"
            added = len(_text_to_diff_lines(normalize_text_for_hash(record.text)))
            removed = 0
            counts["new"] += 1
        elif record.status == 304 or record.content_hash == prev.content_hash:
            change_status = "unchanged"
            added, removed = 0, 0
            counts["unchanged"] += 1
        else:
            change_status = "changed"
            added, removed = compute_line_diff_counts(prev.text, record.text)
            counts["changed"] += 1

        if record.volatile:
            counts["volatile"] += 1

        updated = replace(record, change_status=change_status)
        updated_results.append(updated)

        change_rows.append(
            {
                "id": updated.id,
                "url": updated.url,
                "change_status": change_status,
                "previous_hash": prev.content_hash if prev is not None else "",
                "current_hash": updated.content_hash,
                "added_lines": added,
                "removed_lines": removed,
                "etag": updated.etag,
                "last_modified": updated.last_modified,
                "volatile": updated.volatile,
                "error": updated.error,
            }
        )

        # Update in-memory hint map for subsequent monitor runs, and persist if requested.
        if not updated.error:
            new_hint = SnapshotHint(
                url=updated.url,
                content_hash=updated.content_hash,
                etag=updated.etag,
                last_modified=updated.last_modified,
                page_size_bytes=updated.page_size_bytes,
                text=updated.text,
                title=updated.title,
                link_count=updated.link_count,
                word_count=updated.word_count,
                final_url=updated.final_url,
                content_type=updated.content_type,
                meta_description=updated.meta_description,
                canonical_url=updated.canonical_url,
                html_lang=updated.html_lang,
                page_type=updated.page_type,
            )
            previous_hints[updated.url] = new_hint

            if snap_path is not None:
                target = snapshot_file_for_url(snap_path, updated.url)
                target.write_text(
                    json.dumps(
                        {
                            "url": new_hint.url,
                            "final_url": new_hint.final_url,
                            "content_hash": new_hint.content_hash,
                            "etag": new_hint.etag,
                            "last_modified": new_hint.last_modified,
                            "page_size_bytes": new_hint.page_size_bytes,
                            "text": new_hint.text,
                            "title": new_hint.title,
                            "link_count": new_hint.link_count,
                            "word_count": new_hint.word_count,
                            "content_type": new_hint.content_type,
                            "meta_description": new_hint.meta_description,
                            "canonical_url": new_hint.canonical_url,
                            "html_lang": new_hint.html_lang,
                            "page_type": new_hint.page_type,
                            "crawled_at": updated.crawled_at,
                        },
                        indent=2,
                        ensure_ascii=False,
                    ),
                    encoding="utf-8",
                )

    if changes_csv_path is not None:
        csv_target = Path(changes_csv_path)
        csv_target.parent.mkdir(parents=True, exist_ok=True)
        with csv_target.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=CHANGES_FIELDNAMES)
            writer.writeheader()
            writer.writerows(change_rows)

    return updated_results, counts
