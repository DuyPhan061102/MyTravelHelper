"""
Modular Translation Service for MyTravelHelper (Week 09 Upgrade).

Isolates Google's machine translation (`googletrans 4.x`) behind a clean interface
(`translate_text`, `detect_language`, `translate_for_nlp`) so the underlying
translation provider can be swapped without modifying `nlp_service.py` or `app.py`.
"""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Coroutine, Dict, Optional, TypeVar

from googletrans import LANGUAGES, Translator

T = TypeVar("T")

SUPPORTED_DIRECTION_LABELS: Dict[str, tuple[str, str]] = {
    "English → Vietnamese": ("en", "vi"),
    "Vietnamese → English": ("vi", "en"),
}


def _run_async(coro: Coroutine[Any, Any, T]) -> T:
    """Execute a googletrans 4.x coroutine safely in sync scripts, Streamlit, and Jupyter."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)

    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


async def _detect_async(text: str) -> Dict[str, Any]:
    async with Translator() as translator:
        res = await translator.detect(text)
        lang_code = (getattr(res, "lang", None) or "unknown").lower()
        conf = getattr(res, "confidence", None)
        return {
            "lang": lang_code,
            "lang_name": LANGUAGES.get(lang_code, lang_code).title(),
            "confidence": round(float(conf), 4) if conf is not None else None,
        }


async def _translate_async(text: str, src: str, dest: str) -> Dict[str, Any]:
    async with Translator() as translator:
        res = await translator.translate(text, src=src, dest=dest)
        detected_src = (getattr(res, "src", None) or src).lower()
        translated = getattr(res, "text", "") or ""
        return {
            "original_text": text,
            "translated_text": translated,
            "src": detected_src,
            "src_name": LANGUAGES.get(detected_src, detected_src).title(),
            "dest": dest.lower(),
            "dest_name": LANGUAGES.get(dest.lower(), dest).title(),
            "pronunciation": getattr(res, "pronunciation", None),
            "is_translated": translated.strip().lower() != text.strip().lower(),
        }


def detect_language(text: str) -> Dict[str, Any]:
    """Detect the language of `text` using googletrans 4.x."""
    cleaned = text.strip()
    if not cleaned:
        return {"lang": "unknown", "lang_name": "Unknown", "confidence": None}
    return _run_async(_detect_async(cleaned))


def translate_text(
    text: str,
    src: str = "auto",
    dest: str = "en",
) -> Dict[str, Any]:
    """
    Translate `text` from `src` language to `dest` language using Google Translate.

    Returns a dictionary containing `original_text`, `translated_text`, `src`, `dest`,
    and `is_translated` (True when output genuinely differs from input).
    """
    cleaned = text.strip()
    if not cleaned:
        return {
            "original_text": text,
            "translated_text": "",
            "src": src,
            "src_name": LANGUAGES.get(src, src).title(),
            "dest": dest,
            "dest_name": LANGUAGES.get(dest, dest).title(),
            "pronunciation": None,
            "is_translated": False,
        }
    return _run_async(_translate_async(cleaned, src=src, dest=dest))


def translate_for_nlp(
    text: str,
    target_lang: str = "en",
) -> Dict[str, Any]:
    """
    Detect language and translate `text` into `target_lang` only if needed.

    Useful as a preprocessing bridge before downstream NLP tasks; falls back
    gracefully to the original text if the translation network call fails.
    """
    cleaned = text.strip()
    if not cleaned:
        return {
            "original_text": text,
            "nlp_text": "",
            "detected_lang": "unknown",
            "detected_lang_name": "Unknown",
            "was_translated": False,
            "error": None,
        }

    try:
        det = detect_language(cleaned)
        lang = det["lang"]
        if lang == target_lang:
            return {
                "original_text": cleaned,
                "nlp_text": cleaned,
                "detected_lang": lang,
                "detected_lang_name": det["lang_name"],
                "was_translated": False,
                "error": None,
            }

        tr = translate_text(cleaned, src=lang if lang != "unknown" else "auto", dest=target_lang)
        return {
            "original_text": cleaned,
            "nlp_text": tr["translated_text"] or cleaned,
            "detected_lang": tr["src"],
            "detected_lang_name": tr["src_name"],
            "was_translated": tr["is_translated"],
            "error": None,
        }
    except Exception as exc:
        return {
            "original_text": cleaned,
            "nlp_text": cleaned,
            "detected_lang": "unknown",
            "detected_lang_name": "Unknown",
            "was_translated": False,
            "error": str(exc),
        }
