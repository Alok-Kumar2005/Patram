"""Unified async document reader package."""

from backend.app.core.reader.base import (
    DocumentReader,
    ImageInput,
    ParseFormat,
    ProviderName,
    ReaderResult,
    encode_image_to_data_url,
)
from backend.app.core.reader.factory import get_reader
from backend.app.core.reader.gemini import GeminiReader
from backend.app.core.reader.patram_api import PatramApiReader
from backend.app.core.reader.patram_modal import PatramModalReader

__all__ = [
    "DocumentReader",
    "GeminiReader",
    "ImageInput",
    "ParseFormat",
    "PatramApiReader",
    "PatramModalReader",
    "ProviderName",
    "ReaderResult",
    "encode_image_to_data_url",
    "get_reader",
]

