import sys
import time
import random
from typing import Optional, List
from pathlib import Path
import unicodedata
import html
import re
import requests
from requests.adapters import HTTPAdapter, Retry
import cloudscraper
import trafilatura
from bs4 import BeautifulSoup
from tqdm import tqdm
from yt_dlp import YoutubeDL
from src.sim import load_dataset

# Playwright síncrono
from playwright.sync_api import sync_playwright

# ----------------------------
# CONFIG
# ----------------------------
USER_AGENTS = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/117.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 13_4) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/16.4 Safari/605.1.15",
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/118.0.0.0 Safari/537.36",
]

DEFAULT_TIMEOUT = 15  # segundos
MAX_RETRIES = 3

# Lista de proxies (si tienes). Déjalo vacío si no usas proxies.
PROXIES = []

# ----------------------------
# UTIL - sesión requests con reintentos
# ----------------------------
def requests_session_with_retries(timeout=DEFAULT_TIMEOUT):
    s = requests.Session()
    retries = Retry(total=MAX_RETRIES, backoff_factor=0.8, status_forcelist=[429, 500, 502, 503, 504])
    s.mount('http://', HTTPAdapter(max_retries=retries))
    s.mount('https://', HTTPAdapter(max_retries=retries))
    s.headers.update({
        "User-Agent": random.choice(USER_AGENTS),
        "Accept-Language": "en-US,en;q=0.9,es;q=0.8",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    })
    s.timeout = timeout
    return s

# ----------------------------
# Fase 1: intento con requests estándar
# ----------------------------
def fetch_requests(url: str, proxies: Optional[List[str]] = None, timeout=DEFAULT_TIMEOUT) -> Optional[str]:
    s = requests_session_with_retries(timeout)
    if proxies:
        proxy = random.choice(proxies)
        s.proxies.update({"http": proxy, "https": proxy})
    try:
        resp = s.get(url, timeout=timeout)
        resp.raise_for_status()
        return resp.text
    except Exception:
        return None

# ----------------------------
# Fase 2: cloudscraper (Cloudflare simple)
# ----------------------------
def fetch_cloudscraper(url: str, timeout=DEFAULT_TIMEOUT) -> Optional[str]:
    try:
        scraper = cloudscraper.create_scraper()
        resp = scraper.get(url, timeout=timeout)
        resp.raise_for_status()
        return resp.text
    except Exception:
        return None

# ----------------------------
# Extracción de texto principal
# ----------------------------
def clean_text(text: str) -> str:
    """
    Normaliza, unescapea entidades HTML, elimina caracteres de control
    y colapsa espacios y nuevas líneas para obtener texto legible.
    """
    if not text:
        return ""
    # Unescape HTML entities
    text = html.unescape(text)
    # Normalize unicode
    text = unicodedata.normalize("NFKC", text)
    # Remove control chars except newline and tab
    text = ''.join(ch for ch in text if ch == '\n' or ch == '\t' or ord(ch) >= 32)
    # Convert CRLF to LF
    text = text.replace('\r\n', '\n').replace('\r', '\n')
    # Replace sequences of many newlines by two (paragraph separation)
    text = re.sub(r'\n{3,}', '\n\n', text)
    # Collapse many spaces/tabs
    text = re.sub(r'[ \t]{2,}', ' ', text)
    # Trim spaces on each line and remove trailing/leading blank lines
    lines = [ln.strip() for ln in text.splitlines()]
    # Remove lines that are obviously boilerplate (short social links / repeated copyright)
    cleaned_lines = []
    for ln in lines:
        if not ln:
            cleaned_lines.append("")  # keep paragraph breaks
            continue
        low = ln.lower()
        # heurísticas simples para eliminar menús / botones típicos
        if len(ln) < 30 and (low.startswith("home") or low.startswith("menu") or
                             low.startswith("buscar") or low.startswith("subscribe") or
                             low.startswith("follow") or low.startswith("share") or
                             "©" in ln or "facebook" in low or "twitter" in low or "instagram" in low):
            continue
        cleaned_lines.append(ln)
    # Reconstruct, collapsing multiple blank lines
    out = []
    prev_blank = False
    for ln in cleaned_lines:
        if ln == "":
            if not prev_blank:
                out.append("")  # keep a single blank line
            prev_blank = True
        else:
            out.append(ln)
            prev_blank = False
    out_text = "\n".join(out).strip()
    return out_text

def extract_text(html_content: str, url: Optional[str] = None) -> str:
    """
    Extrae texto principal intentando con trafilatura primero. Si falla,
    hace un fallback por DOM con BeautifulSoup y aplica `clean_text`.
    Esta versión no contiene heurísticas ni eliminación especial de banners.
    """
    if not html_content:
        return ""

    # Intento principal con trafilatura
    try:
        downloaded = trafilatura.extract(html_content, url=url, include_tables=False)
        if downloaded and downloaded.strip():
            return clean_text(downloaded)
    except Exception:
        pass

    # Fallback: parsear DOM y construir texto a partir de títulos/párrafos/listas
    try:
        soup = BeautifulSoup(html_content, "html.parser")
    except Exception:
        return clean_text(html_content)

    # eliminar elementos no deseados
    for tag in soup(["script", "style", "noscript", "header", "footer", "svg", "iframe", "form", "input", "button", "nav", "aside"]):
        tag.decompose()

    parts = []
    for tag in soup.find_all(["h1", "h2", "h3", "h4", "h5", "p", "li", "blockquote", "pre"]):
        text = tag.get_text(separator=" ", strip=True)
        if not text:
            continue
        name = tag.name.lower()
        if name.startswith("h"):
            parts.append("\n\n" + text + "\n\n")
        elif name == "li":
            parts.append("- " + text)
        elif name in ("blockquote", "pre"):
            parts.append("\n\n" + text + "\n\n")
        else:
            parts.append(text)

    if not parts:
        fallback = soup.get_text(separator="\n", strip=True)
        return clean_text(fallback)

    raw = "\n".join(parts)
    return clean_text(raw)

def fetch_youtube(url: str) -> Optional[str]:
    """
    Extrae título, descripción y subtítulos automáticos (si hay) usando yt-dlp.
    Requiere: pip install yt-dlp
    """

    try:
        ydl_opts = {"quiet": True, "skip_download": True}
        with YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=False)
    except Exception:
        return None

    parts = []
    title = info.get("title")
    if title:
        parts.append(title)
    desc = info.get("description")
    if desc:
        parts.append(desc)

    # intentar bajar subtítulos automáticos si existen (automatic_captions o subtitles)
    caps = info.get("automatic_captions") or info.get("subtitles")
    if caps and isinstance(caps, dict):
        try:
            # coger el primer idioma y primer formato disponible
            lang = next(iter(caps.keys()))
            formats = caps.get(lang) or []
            if formats:
                cap_url = formats[0].get("url")
                if cap_url:
                    r = requests.get(cap_url, timeout=15)
                    if r.ok and r.text:
                        # quitar timestamps/vtt -> quedarnos con líneas de texto
                        lines = []
                        for ln in r.text.splitlines():
                            if re.match(r'^\d+$', ln):  # cue numbers
                                continue
                            if '-->' in ln:  # timing lines
                                continue
                            ln = ln.strip()
                            if not ln:
                                continue
                            lines.append(ln)
                        if lines:
                            parts.append("\n\nCaptions:\n\n" + "\n".join(lines))
        except Exception:
            # no crítico; seguir con lo que tengamos
            pass

    if not parts:
        return None
    return clean_text("\n\n".join(parts))


# ----------------------------
# Pipeline: intenta varios métodos en orden (síncrono)
# ----------------------------
def fetch_with_fallback(url: str, use_proxies: bool = bool(PROXIES)) -> dict:
    result = {"url": url, "method": None, "text": None, "error": None}

    # manejo especial para YouTube antes de renderizar JS completo
    if re.search(r'(?:youtu\.be|youtube\.com)', url, re.I):
        ytxt = fetch_youtube(url)
        if ytxt:
            result["method"] = "yt-dlp"
            result["text"] = ytxt
            return result
        # si yt-dlp no devuelve nada útil, seguimos con los otros métodos

    html = fetch_requests(url, proxies=PROXIES if use_proxies else None)
    if html:
        result["method"] = "requests"
        result["text"] = extract_text(html, url)
        return result

    html = fetch_cloudscraper(url)
    if html:
        result["method"] = "cloudscraper"
        result["text"] = extract_text(html, url)
        return result

    result["error"] = "All methods failed or page blocked (or requires manual CAPTCHA)."
    return result

# ----------------------------
# Ejecución para lista de URLs (sencilla, secuencial)
# ----------------------------
def main(urls: List[str]) -> List[dict]:
    results = []
    total = len(urls)

    with tqdm(total=total, desc=f"Scraping 0/{total}", unit="page") as progress:
        for i, url in enumerate(urls, start=1):
            try:
                res = fetch_with_fallback(url)
            except Exception as e:
                res = {"url": url, "method": None, "text": None, "error": str(e)}
            results.append(res)

            # Actualiza progreso y muestra método (si se conoce)
            progress.update(1)
            method = res.get("method") or ("ERR" if res.get("error") else "unknown")
            try:
                progress.set_description(f"Scraping {i}/{total}")
                progress.set_postfix_str(f"method={method}")
            except Exception:
                # no crítico, ignorar si la terminal no soporta algo
                pass

    return results

# ----------------------------
# Guardar resultados
# ----------------------------
def save_results(results: List[dict], outdir="scraped_pages"):
    outdir_p = Path(outdir)
    outdir_p.mkdir(parents=True, exist_ok=True)
    index = []
    success_count = 0
    error_count = 0

    for r in results:
        url = r.get("url", "")
        safe_name = (url or "unknown").replace("://", "_").replace("/", "_").replace("?", "_")[:200]
        filename = outdir_p / f"{safe_name}.txt"

        original_method = r.get("method")
        error_msg = r.get("error")
        text = r.get("text")

        if text:
            # Éxito: guardamos el texto en disco y ponemos el método real (o "unknown")
            filename.write_text(text, encoding="utf-8")
            success_count += 1
            method_field = original_method or "unknown"
            file_path = str(filename)
        else:
            # Fallo: no guardamos ningún archivo, marcamos method como "FAIL" en el índice
            method_field = "FAIL"
            file_path = None
            error_count += 1

        index.append({
            "url": url,
            "file": file_path,
            "method": method_field,
            "error": error_msg
        })

    summary = {
        "total": len(results),
        "success": success_count,
        "errors": error_count,
        "success_rate": round(success_count / len(results), 3) if results else 0
    }

    import json
    output = {"results": index, "summary": summary}

    (outdir_p / "index.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    print(f"Saved {success_count} files to {outdir_p} ( {len(results)} URLs processed, {error_count} failed )")

# ----------------------------
# PUNTO DE ENTRADA
# ----------------------------
if __name__ == "__main__":
    _, df = load_dataset()
    try:
        urls = df['url'].tolist()
    except Exception as e:
        print("Error: no se encontró la columna 'url' en el DataFrame devuelto por load_dataset().")
        raise

    # Ejecuta el pipeline de forma secuencial (sin concurrencia)
    results = main(urls)
    save_results(results)

# OJO! Youtube y Yahoo no sacan bien el texto