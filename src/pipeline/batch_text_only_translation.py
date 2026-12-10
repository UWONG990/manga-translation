"""Batch text-only translation for Open-Mantra annotation.json.

Translates Japanese bubbles from annotation.json without images or visual context,
saving:
1. Per-page `<output_dir>/<book>_<page>/text_only_translation.json` files
   compatible with `batch_evaluate.py` (BLEURT) and
   `evaluate_advanced_metrics.py` (COMET-QE / M-Prometheus).
2. A combined `<output_dir>/annotation_translated.json` mirroring `annotation.json`
   with `text_en` replaced by the model's translations.

Supports page-level checkpointing/resume by default.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.translation.translator import OllamaVisionTranslator


def extract_page_annotation_items(page: dict[str, Any]) -> list[dict[str, Any]]:
    """Extract aligned Japanese/English bubble pairs from a single annotation page.

    Skips bubbles where either `text_en` or `text_ja` is missing/blank (some
    Open-Mantra annotation rows have an English reference with an empty `text_ja`).
    """
    aligned_texts: list[dict[str, Any]] = []
    for index, item in enumerate(page.get("text", [])):
        reference = item.get("text_en", "")
        if not isinstance(reference, str) or not reference.strip():
            continue
        source = item.get("text_ja", "")
        if not isinstance(source, str) or not source.strip():
            continue
        aligned_texts.append(
            {
                "index": index,
                "source_text": source.strip(),
                "reference_text": reference.strip(),
            }
        )
    return aligned_texts


def _load_valid_checkpoint(
    checkpoint_path: Path,
    expected_items: list[dict[str, Any]],
) -> list[dict[str, Any]] | None:
    """Return cached page translations if the checkpoint matches expected bubbles."""
    if not checkpoint_path.is_file():
        return None
    try:
        cached = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None

    if not isinstance(cached, list) or len(cached) != len(expected_items):
        return None

    for cached_item, expected_item in zip(cached, expected_items):
        if not isinstance(cached_item, dict):
            return None
        if cached_item.get("index") != expected_item["index"]:
            return None
        if cached_item.get("source_text") != expected_item["source_text"]:
            return None
        translated_text = cached_item.get("translated_text")
        if not isinstance(translated_text, str) or not translated_text.strip():
            return None

    return cached


def _write_json_atomic(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    tmp_path.replace(path)


def batch_translate_text_only(
    annotation_path: str | Path,
    output_dir: str | Path,
    translator_model: str = "qwen2.5vl:7b",
    ollama_host: str = "http://localhost:11434",
    book_name: str | None = None,
    max_pages: int | None = None,
    overwrite: bool = False,
    translator: OllamaVisionTranslator | None = None,
) -> dict[str, Any]:
    """Translate annotation.json Japanese bubbles in text-only mode with resume support."""
    annotation_path = Path(annotation_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    with annotation_path.open("r", encoding="utf-8") as f:
        annotations = json.load(f)

    if not isinstance(annotations, list):
        raise ValueError(f"Expected a list of books in {annotation_path}")

    if book_name:
        selected_books = [b for b in annotations if b.get("book_title") == book_name]
        if not selected_books:
            available = [b.get("book_title", "") for b in annotations]
            raise ValueError(
                f"Book {book_name!r} not found in {annotation_path}. "
                f"Available books: {', '.join(available)}"
            )
    else:
        selected_books = annotations

    if translator is None:
        translator = OllamaVisionTranslator(
            model=translator_model,
            host=ollama_host,
            target_language="English",
        )

    combined_books: list[dict[str, Any]] = []
    stats = {
        "books_processed": 0,
        "pages_translated": 0,
        "pages_resumed": 0,
        "pages_skipped_empty": 0,
        "bubbles_translated": 0,
        "bubbles_resumed": 0,
    }

    combined_output_path = output_dir / "annotation_translated.json"

    for book in selected_books:
        title = book.get("book_title", "unknown")
        pages = book.get("pages", [])
        if max_pages is not None:
            pages = pages[:max_pages]

        translated_book = copy.deepcopy(book)
        translated_book["pages"] = copy.deepcopy(pages)
        combined_books.append(translated_book)
        stats["books_processed"] += 1

        print(f"\n=== Book: {title} ({len(pages)} pages) ===", flush=True)

        for page_idx, (orig_page, out_page) in enumerate(zip(pages, translated_book["pages"])):
            image_rel = orig_page.get("image_paths", {}).get("ja", "")
            page_stem = Path(image_rel).stem if image_rel else f"{page_idx:03d}"
            page_dir = output_dir / f"{title}_{page_stem}"
            page_output_path = page_dir / "text_only_translation.json"

            expected_items = extract_page_annotation_items(orig_page)
            if not expected_items:
                for bubble in out_page.get("text", []):
                    bubble["text_en"] = ""
                stats["pages_skipped_empty"] += 1
                print(f"  [SKIP] {title}_{page_stem}: 0 annotated bubbles", flush=True)
                continue

            cached = None if overwrite else _load_valid_checkpoint(page_output_path, expected_items)
            if cached is not None:
                page_translations = cached
                stats["pages_resumed"] += 1
                stats["bubbles_resumed"] += len(page_translations)
                print(
                    f"  [RESUME] {title}_{page_stem}: {len(page_translations)} bubbles (cached)",
                    flush=True,
                )
            else:
                print(
                    f"  [TRANSLATE] {title}_{page_stem}: {len(expected_items)} bubbles...",
                    flush=True,
                )
                page_translations = []
                for item in expected_items:
                    translated_text = translator.translate_text_only(item["source_text"])
                    if not translated_text:
                        raise ValueError(
                            f"Text-only translation was empty for {title}_{page_stem} "
                            f"bubble {item['index']}."
                        )
                    page_translations.append(
                        {
                            "index": item["index"],
                            "source_text": item["source_text"],
                            "reference_text": item["reference_text"],
                            "translated_text": translated_text,
                        }
                    )
                _write_json_atomic(page_output_path, page_translations)
                stats["pages_translated"] += 1
                stats["bubbles_translated"] += len(page_translations)

            # Update combined annotation copy with translated text_en values
            out_bubbles = out_page.get("text", [])
            translated_by_index = {item["index"]: item["translated_text"] for item in page_translations}
            for idx, bubble in enumerate(out_bubbles):
                if idx in translated_by_index:
                    bubble["text_en"] = translated_by_index[idx]
                else:
                    bubble["text_en"] = ""

            # Save combined progress after every page
            _write_json_atomic(combined_output_path, combined_books)

    _write_json_atomic(combined_output_path, combined_books)
    return {
        "output_dir": str(output_dir),
        "combined_annotation_path": str(combined_output_path),
        "stats": stats,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Batch translate Japanese bubbles in annotation.json using text-only mode."
    )
    parser.add_argument(
        "--annotation",
        default=str(REPO_ROOT / "open-mantra-dataset" / "annotation.json"),
        help="Path to annotation.json.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(REPO_ROOT / "outputs" / "qwen-text-only"),
        help="Directory to store per-page text_only_translation.json and combined annotation_translated.json.",
    )
    parser.add_argument(
        "--translator-model",
        default="qwen2.5vl:7b",
        help="Ollama model name for text-only translation.",
    )
    parser.add_argument(
        "--ollama-host",
        default="http://localhost:11434",
        help="Ollama server URL.",
    )
    parser.add_argument(
        "--book",
        default=None,
        help="Optional book title to translate (omit to translate all books in annotation.json).",
    )
    parser.add_argument(
        "--max-pages",
        type=int,
        default=None,
        help="Optional max pages per book (useful for quick testing).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-translate pages even if a valid text_only_translation.json checkpoint already exists.",
    )
    args = parser.parse_args()

    result = batch_translate_text_only(
        annotation_path=args.annotation,
        output_dir=args.output_dir,
        translator_model=args.translator_model,
        ollama_host=args.ollama_host,
        book_name=args.book,
        max_pages=args.max_pages,
        overwrite=args.overwrite,
    )
    stats = result["stats"]
    print("\n=== Batch Text-Only Translation Complete ===", flush=True)
    print(f"Output directory: {result['output_dir']}", flush=True)
    print(f"Combined file:    {result['combined_annotation_path']}", flush=True)
    print(
        f"Books: {stats['books_processed']} | "
        f"Pages translated: {stats['pages_translated']} | "
        f"Pages resumed: {stats['pages_resumed']} | "
        f"Bubbles translated: {stats['bubbles_translated']} | "
        f"Bubbles resumed: {stats['bubbles_resumed']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
