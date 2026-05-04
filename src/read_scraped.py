from pathlib import Path
from typing import Optional
import json

# We assume the project directory is the parent of `src/`
PROJECT_ROOT = Path(__file__).resolve().parent.parent

def _resolve_outdir(outdir: str) -> Path:
    p = Path(outdir)
    if not p.is_absolute():
        p = (PROJECT_ROOT / p).resolve()
    return p

def read_scraped_text_for_url(url: str, outdir: str = "scraped_pages", encoding: str = "utf-8", max_chars: Optional[int] = 10000) -> Optional[str]:
    """
    Searches in `outdir/index.json` for the entry for `url` and returns the content of the
    saved file (string) if it exists and is readable. If not, returns None.
    - outdir: can be relative (resolved with respect to the project root).
    - max_chars: optional maximum number of characters to return. If provided and non-negative,
        only the first `max_chars` characters of the file will be returned (useful to limit prompt size).
    """
    if not url:
        return None

    outdir_p = _resolve_outdir(outdir)
    index_path = outdir_p / "index.json"
    if not index_path.exists():
        return None

    try:
        index_data = json.loads(index_path.read_text(encoding=encoding))
        results = index_data.get("results", [])
    except Exception:
        return None

    def _resolve_file_path(file_field: Optional[str]) -> Optional[Path]:
        if not file_field:
            return None
        p = Path(file_field)
        if not p.is_absolute():
            p = (outdir_p / p.name).resolve()
        return p if p.exists() else None

    # 1) Exact match
    for entry in results:
        if entry.get("url") == url:
            candidate = _resolve_file_path(entry.get("file"))
            if candidate:
                try:
                    text = candidate.read_text(encoding=encoding)
                    if max_chars is not None and max_chars >= 0:
                        return text[:max_chars]
                    return text
                except Exception:
                    return None

    # 2) Match with/without trailing slash
    url_alt = url.rstrip("/") if url.endswith("/") else url + "/"
    for entry in results:
        if entry.get("url") == url_alt:
            candidate = _resolve_file_path(entry.get("file"))
            if candidate:
                try:
                    text = candidate.read_text(encoding=encoding)
                    if max_chars is not None and max_chars >= 0:
                        return text[:max_chars]
                    return text
                except Exception:
                    return None

    # 3) Substring tolerant search
    for entry in results:
        entry_url = entry.get("url") or ""
        if url in entry_url or entry_url in url:
            candidate = _resolve_file_path(entry.get("file"))
            if candidate:
                try:
                    text = candidate.read_text(encoding=encoding)
                    if max_chars is not None and max_chars >= 0:
                        return text[:max_chars]
                    return text
                except Exception:
                    return None

    return None