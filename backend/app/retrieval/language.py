"""Indian-language script detection and optional query translation for BM25."""

from __future__ import annotations

from typing import TYPE_CHECKING

from backend.app.core.logging import get_logger

if TYPE_CHECKING:
    from backend.app.retrieval.llm import LLMClient

logger = get_logger(__name__)

# Unicode block ranges for major Indian scripts.
_INDIC_SCRIPTS: tuple[tuple[str, int, int], ...] = (
    ("hi", 0x0900, 0x097F),  # Devanagari (Hindi, Marathi, Sanskrit, Nepali)
    ("bn", 0x0980, 0x09FF),  # Bengali / Assamese
    ("pa", 0x0A00, 0x0A7F),  # Gurmukhi (Punjabi)
    ("gu", 0x0A80, 0x0AFF),  # Gujarati
    ("or", 0x0B00, 0x0B7F),  # Odia
    ("ta", 0x0B80, 0x0BFF),  # Tamil
    ("te", 0x0C00, 0x0C7F),  # Telugu
    ("kn", 0x0C80, 0x0CFF),  # Kannada
    ("ml", 0x0D00, 0x0D7F),  # Malayalam
)

_LANGUAGE_NAMES: dict[str, str] = {
    "en": "English",
    "hi": "Hindi",
    "bn": "Bengali",
    "pa": "Punjabi",
    "gu": "Gujarati",
    "or": "Odia",
    "ta": "Tamil",
    "te": "Telugu",
    "kn": "Kannada",
    "ml": "Malayalam",
}

_TRANSLATE_SYSTEM_PROMPT = (
    "You translate search queries written in Indian languages into concise, accurate English "
    "suitable for keyword (BM25) document retrieval. Preserve numbers, dates, proper nouns, "
    "acronyms, and technical terms. Output ONLY the English translation with no quotes or "
    "explanation."
)


def detect_language(text: str) -> tuple[str, bool]:
    """Detect whether text is primarily an Indian script.

    Returns ``(language_code, is_indic)``. Defaults to ``("en", False)`` for Latin/ASCII text.
    """
    counts: dict[str, int] = {}
    for ch in text:
        cp = ord(ch)
        for code, start, end in _INDIC_SCRIPTS:
            if start <= cp <= end:
                counts[code] = counts.get(code, 0) + 1
                break
    if not counts:
        return "en", False
    best_code = max(counts, key=lambda k: counts[k])
    return best_code, True


def language_display_name(code: str) -> str:
    """Return a human-readable language name for prompt instructions."""
    return _LANGUAGE_NAMES.get(code, "the same language as the user's question")


async def translate_query_to_english(
    query: str,
    llm_client: LLMClient,
    *,
    enabled: bool = True,
) -> tuple[str, str, bool]:
    """Translate an Indian-language query to English for BM25 retrieval.

    Returns ``(bm25_query, detected_language, was_translated)``.
    The original query is always preserved by the caller for dense retrieval and answering.
    """
    lang_code, is_indic = detect_language(query)
    if not is_indic or not enabled:
        return query, lang_code, False

    try:
        translated = await llm_client.acomplete(
            system_prompt=_TRANSLATE_SYSTEM_PROMPT,
            user_prompt=(
                f"Translate this {language_display_name(lang_code)} query to English:\n{query}"
            ),
            temperature=0.0,
        )
        cleaned = translated.strip().strip('"').strip("'")
        if not cleaned:
            return query, lang_code, False
        logger.info(
            "query_translated_for_bm25",
            detected_language=lang_code,
            original_length=len(query),
            translated_length=len(cleaned),
        )
        return cleaned, lang_code, True
    except Exception as exc:
        logger.warning(
            "query_translation_failed_using_original",
            detected_language=lang_code,
            error_type=type(exc).__name__,
            error=str(exc),
        )
        return query, lang_code, False
