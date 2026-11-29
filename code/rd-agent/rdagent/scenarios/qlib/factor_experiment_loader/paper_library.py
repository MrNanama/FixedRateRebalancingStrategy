"""Read each research paper once and keep what was learned, so that one hypothesis can draw on all of them.

A reading is saved under a key made from the paper's text, the reading prompts and the chat model, so it is
paid for again only when one of those changes.
"""

import hashlib
import json
import os
import unicodedata
from pathlib import Path

from rdagent.components.document_reader.document_reader import (
    load_and_process_pdfs_by_langchain,
)
from rdagent.log import rdagent_logger as logger
from rdagent.oai.llm_conf import LLM_SETTINGS
from rdagent.scenarios.qlib.factor_experiment_loader import pdf_loader
from rdagent.utils.agent.tpl import T

CACHE_VERSION = "1"
READING_PROMPTS = (
    "classify_system",
    "extract_factors_system",
    "extract_factors_follow_user",
    "extract_factor_formulation_system",
    "extract_factor_formulation_user",
    "factor_viability_system",
    "factor_adapt_system",
)
MIN_TEXT_CHARS = 500
MAX_QUOTES = 3


def _normalise(text: str) -> str:
    """Letters and digits only, so line breaks, hyphenation and quote styles do not matter.

    Letter pairs usually typeset as ligatures are removed from both sides, because some PDF text layers
    lose them entirely ("different" is read as "dierent").
    """
    plain = "".join(c for c in unicodedata.normalize("NFKC", text).lower() if c.isalnum())
    for ligature in ("ffi", "ffl", "ff", "fi", "fl"):
        plain = plain.replace(ligature, "")
    return plain


def verified_quotes(quotes: list, text: str) -> list[str]:
    """Keep only quotations that really occur in the paper."""
    haystack = _normalise(text)
    kept: list[str] = []
    for quote in quotes if isinstance(quotes, list) else []:
        if not isinstance(quote, str):
            continue
        quote = " ".join(quote.split())
        needle = _normalise(quote)
        if len(needle) >= 30 and needle in haystack and quote not in kept:
            kept.append(quote)
    return kept[:MAX_QUOTES]


def _cache_key(text: str) -> str:
    prompts = "".join(T(f".prompts:{name}").template for name in READING_PROMPTS)
    parts = (CACHE_VERSION, LLM_SETTINGS.chat_model, prompts, text)
    return hashlib.sha256("\x00".join(parts).encode()).hexdigest()


def read_paper(path: str, text: str) -> dict:
    """What one paper contributes: whether it is relevant, its mechanism, quotations and computable factors."""
    if pdf_loader.classify_report_from_dict({path: text})[path]["class"] != 1:
        return {"relevant": False, "summary": "", "quotes": [], "factors": {}}
    notes: dict = {}
    factors = pdf_loader.__extract_factor_and_formulation_from_one_report(text, notes)
    return {
        "relevant": True,
        "summary": notes.get("summary", ""),
        "quotes": notes.get("quotes", []),  # as given; checked against the paper every time they are used
        "factors": pdf_loader.viable_factors(factors) if factors else {},
    }


def read_library(pdf_paths: list[Path], cache_folder: Path) -> list[dict]:
    """Read every paper, reusing saved readings.

    Raises if any paper cannot be read: a hypothesis meant to draw on all papers must not silently omit one.
    Readings that succeeded are saved, so running again only pays for what is missing.
    """
    cache_folder.mkdir(parents=True, exist_ok=True)
    papers: list[dict] = []
    failures: list[str] = []
    for number, path in enumerate(pdf_paths, start=1):
        label = f"Paper {number}/{len(pdf_paths)} {path.name}"
        try:
            text = "".join(load_and_process_pdfs_by_langchain(str(path)).values())
            if len(text.strip()) < MIN_TEXT_CHARS:
                raise ValueError(f"almost no text could be read; for a scan, put OCR text in {path.stem}.txt beside it")
            saved = cache_folder / f"{_cache_key(text)}.json"
            if saved.is_file():
                reading = json.loads(saved.read_text())
                logger.info(f"{label}: using saved reading")
            else:
                logger.info(f"{label}: reading")
                reading = read_paper(str(path), text)
                partial = saved.with_suffix(".tmp")
                partial.write_text(json.dumps(reading, indent=1))
                os.replace(partial, saved)
        except Exception as error:  # noqa: BLE001 - collect every failure, then stop with all of them
            logger.warning(f"{label}: could not be read: {error}")
            failures.append(f"{path}: {error}")
            continue
        quotes = verified_quotes(reading["quotes"], text)
        if len(quotes) < min(len(reading["quotes"] or []), MAX_QUOTES):
            logger.warning(f"{label}: some quotations are not word for word in the paper; they are not used")
        reading = {**reading, "quotes": quotes}
        logger.info(
            f"{label}: relevant={reading['relevant']}, quotations={len(reading['quotes'])}, "
            f"computable factors={len(reading['factors'])}"
        )
        papers.append({"file": str(path), **reading})
    if failures:
        raise RuntimeError(
            "These papers could not be read (run again to retry; other readings are saved):\n" + "\n".join(failures)
        )
    return papers
