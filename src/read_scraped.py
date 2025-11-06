from pathlib import Path
from typing import Optional
import json

# Asumimos que el directorio del proyecto es el padre de `src/`
PROJECT_ROOT = Path(__file__).resolve().parent.parent

def _resolve_outdir(outdir: str) -> Path:
    p = Path(outdir)
    if not p.is_absolute():
        p = (PROJECT_ROOT / p).resolve()
    return p

def read_scraped_text_for_url(url: str, outdir: str = "scraped_pages", encoding: str = "utf-8") -> Optional[str]:
    """
    Busca en `outdir/index.json` la entrada para `url` y devuelve el contenido del
    fichero guardado (string) si existe y es legible. Si no, devuelve None.
    - outdir: puede ser relativo (resuelto respecto a la raiz del proyecto).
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

    # 1) Coincidencia exacta
    for entry in results:
        if entry.get("url") == url:
            candidate = _resolve_file_path(entry.get("file"))
            if candidate:
                try:
                    return candidate.read_text(encoding=encoding)
                except Exception:
                    return None

    # 2) Coincidencia con/ sin slash final
    url_alt = url.rstrip("/") if url.endswith("/") else url + "/"
    for entry in results:
        if entry.get("url") == url_alt:
            candidate = _resolve_file_path(entry.get("file"))
            if candidate:
                try:
                    return candidate.read_text(encoding=encoding)
                except Exception:
                    return None

    # 3) Búsqueda tolerante por substring
    for entry in results:
        entry_url = entry.get("url") or ""
        if url in entry_url or entry_url in url:
            candidate = _resolve_file_path(entry.get("file"))
            if candidate:
                try:
                    return candidate.read_text(encoding=encoding)
                except Exception:
                    return None

    return None