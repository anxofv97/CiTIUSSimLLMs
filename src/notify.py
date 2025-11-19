import os
import requests
from datetime import datetime
import time
from typing import Dict, Tuple
import logging

logger = logging.getLogger(__name__)

# THESE ENV VARS MUST BE SET TO ENABLE TELEGRAM NOTIFICATIONS. Create Bot with BotFather and get your token and chat_id to receive private notifications.
TOKEN = os.getenv("TG_TOKEN")
CHAT_ID = os.getenv("TG_CHAT_ID")

# Almacenamos en memoria los inicios: process_name -> (timestamp_unix_start, formatted_start_str)
_starts: Dict[str, Tuple[float, str]] = {}


def _now_local_str() -> str:
    """Devuelve la fecha/hora local formateada para el prefijo de log."""
    return datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S")


def send_telegram(text: str) -> None:
    """
    Envía un mensaje por Telegram (si hay credenciales) o lo imprime.
    Siempre añade el prefijo de log (fecha/hora local) al mensaje.
    """
    log_text = f"{_now_local_str()} - {text}"

    if not TOKEN or not CHAT_ID:
        logger.warning("Credenciales de Telegram no configuradas. Mensaje no enviado.")
        return

    url = f"https://api.telegram.org/bot{TOKEN}/sendMessage"
    data = {"chat_id": CHAT_ID, "text": log_text}
    try:
        r = requests.post(url, json=data, timeout=10)
        r.raise_for_status()
    except Exception as e:
        # Imprimimos el log con prefijo y el error, no propagamos
        logger.exception(f"Error enviando Telegram: {e}")
    else:
        logger.info(f"Mensaje de TG enviado: {log_text}")


def _format_elapsed_hms(seconds: float) -> str:
    """
    Formatea segundos en HH:MM:SS (dos dígitos por componente).
    """
    total = int(round(seconds))
    h = total // 3600
    m = (total % 3600) // 60
    s = total % 60
    return f"{h:02d}:{m:02d}:{s:02d}"


def _format_start_ts_local(ts: float) -> str:
    """
    Formatea un timestamp (segundos desde epoch) a 'YYYY-MM-DD HH:MM:SS' en la zona horaria local.
    """
    dt_local = datetime.fromtimestamp(ts).astimezone()
    return dt_local.strftime("%Y-%m-%d %H:%M:%S")


def notify_start_process(process_name: str, extra_info=None) -> None:
    """
    Registra el inicio de `process_name` (en memoria) usando time.time() y envía un mensaje con timestamp en hora local.
    """
    try:
        if not TOKEN or not CHAT_ID:
            logger.warning("Credenciales de Telegram no configuradas.")
            return
        ts = time.time()
        start_str = _format_start_ts_local(ts)
        _starts[process_name] = (ts, start_str)
        send_telegram(f"'{process_name}' comenzado.")
        if extra_info:
            send_telegram(f"Información adicional: {extra_info}")
    except Exception as e:
        logger.exception(f"Error en notify_start_process: {e}")


def notify_end_process(process_name: str, extra_info=None) -> None:
    """
    Si existe un inicio registrado, calcula la duración usando time.time() y envía el resumen
    con la duración formateada como HH:MM:SS. Si no existe, notifica que no se encontró un inicio.
    """
    try:
        if not TOKEN or not CHAT_ID:
            logger.warning(f"Credenciales de Telegram no configuradas.")
            return
        entry = _starts.pop(process_name, None)
        if entry is None:
            send_telegram(f"⚠️ No hay registro de inicio para '{process_name}'.")
            return

        ts_start, start_str = entry
        elapsed = time.time() - ts_start
        elapsed_str = _format_elapsed_hms(elapsed)
        send_telegram(
            f"✅ '{process_name}' ha terminado. Duración: {elapsed_str}"
        )
        if extra_info:
            send_telegram(f"Información adicional: {extra_info}")
    except Exception as e:
        logger.exception(f"Error en notify_end_process: {e}")