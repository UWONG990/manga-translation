import argparse
import json
import sys
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from PIL import Image

from src.context.context_builder import ContextBuilder
from src.detection.yolo_detector import MangaDetector
from src.ocr.manga_ocr import MangaOCR
from src.translation.translator import OllamaVisionTranslator


def load_annotation_texts_for_image(
    annotation_path: str | Path,
    image_path: str | Path,
) -> list[dict[str, Any]]:
    image_path = Path(image_path)
    book_hint = (
        image_path.parent.parent.name
        if image_path.parent.name.lower() == "ja"
        else None
    )
    with Path(annotation_path).open("r", encoding="utf-8") as file:
        annotations = json.load(file)

    matches = []
    for book in annotations:
        if book_hint and book.get("book_title") != book_hint:
            continue
        for page in book.get("pages", []):
            image_name = Path(page.get("image_paths", {}).get("ja", "")).name
            if image_name == image_path.name:
                matches.append(page)

    if len(matches) != 1:
        raise ValueError(
            f"Expected one annotation page for {image_path.name}, found {len(matches)}."
        )

    aligned_texts = []
    for index, item in enumerate(matches[0].get("text", [])):
        reference = item.get("text_en", "")
        if not isinstance(reference, str) or not reference.strip():
            continue
        source = item.get("text_ja", "")
        if not isinstance(source, str) or not source.strip():
            raise ValueError(
                f"Annotation bubble {index} has an English reference but no Japanese source."
            )
        aligned_texts.append(
            {
                "index": index,
                "source_text": source.strip(),
                "reference_text": reference.strip(),
            }
        )

    if not aligned_texts:
        raise ValueError(f"No Japanese/English annotation pairs found for {image_path.name}.")
    return aligned_texts


def create_run_output_dir(output_root: str | Path, image_path: str | Path) -> Path:
    image_path = Path(image_path)
    if image_path.parent.name.lower() == "ja":
        book_name = image_path.parent.parent.name
    else:
        book_name = image_path.parent.name
    run_name = f"run_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}_{uuid.uuid4().hex[:8]}"
    output_dir = Path(output_root) / run_name / f"{book_name}_{image_path.stem}"
    output_dir.mkdir(parents=True, exist_ok=False)
    return output_dir


def _box_center(box: dict) -> tuple[float, float]:
    x1, y1, x2, y2 = box["bbox"]
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0


def _intersection_area(a: list[float], b: list[float]) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    return (ix2 - ix1) * (iy2 - iy1)


def _box_distance_sq(a: list[float], b: list[float]) -> float:
    dx = max(0.0, a[0] - b[2], b[0] - a[2])
    dy = max(0.0, a[1] - b[3], b[1] - a[3])
    return dx * dx + dy * dy


def _sort_panels_manga_order(panel_boxes: list[dict]) -> list[dict]:
    """Order manga panels using recursive XY-cut (top-to-bottom, right-to-left)."""
    if len(panel_boxes) <= 1:
        return list(panel_boxes)

    # 1. Try horizontal cuts (top-to-bottom panel rows).
    by_top = sorted(panel_boxes, key=lambda b: (b["bbox"][1], -b["bbox"][2]))
    rows: list[list[dict]] = []
    current_row = [by_top[0]]
    row_top = by_top[0]["bbox"][1]
    row_bottom = by_top[0]["bbox"][3]
    for box in by_top[1:]:
        y1, y2 = box["bbox"][1], box["bbox"][3]
        box_h = max(1.0, y2 - y1)
        row_h = max(1.0, row_bottom - row_top)
        overlap = row_bottom - y1
        # Allow slanted/touching horizontal gutters (<= 25% of smaller height) without merging rows.
        if overlap > 0.25 * min(box_h, row_h):
            current_row.append(box)
            row_bottom = max(row_bottom, y2)
        else:
            rows.append(current_row)
            current_row = [box]
            row_top = y1
            row_bottom = y2
    rows.append(current_row)

    if len(rows) > 1:
        ordered: list[dict] = []
        for row in rows:
            ordered.extend(_sort_panels_manga_order(row))
        return ordered

    # 2. Try vertical cuts (right-to-left panel columns).
    by_right = sorted(panel_boxes, key=lambda b: (-b["bbox"][2], b["bbox"][1]))
    cols: list[list[dict]] = []
    current_col = [by_right[0]]
    col_left = by_right[0]["bbox"][0]
    col_right = by_right[0]["bbox"][2]
    for box in by_right[1:]:
        x1, x2 = box["bbox"][0], box["bbox"][2]
        box_w = max(1.0, x2 - x1)
        col_w = max(1.0, col_right - col_left)
        overlap = x2 - col_left
        # Allow slanted vertical gutters (<= 30% of smaller width) without merging columns.
        if overlap > 0.30 * min(box_w, col_w):
            current_col.append(box)
            col_left = min(col_left, x1)
        else:
            cols.append(current_col)
            current_col = [box]
            col_left = x1
            col_right = x2
    cols.append(current_col)

    if len(cols) > 1:
        ordered = []
        for col in cols:
            ordered.extend(_sort_panels_manga_order(col))
        return ordered

    # Base case: inseparable overlapping panels.
    return sorted(panel_boxes, key=lambda b: (-_box_center(b)[0], _box_center(b)[1]))


def _sort_bubbles_in_panel(text_boxes: list[dict]) -> list[dict]:
    """Sort bubbles inside one manga panel: right-to-left columns, then top-to-bottom."""
    if len(text_boxes) <= 1:
        return list(text_boxes)

    # Group bubbles with overlapping X intervals into vertical columns (right-to-left).
    by_right = sorted(text_boxes, key=lambda b: (-b["bbox"][2], _box_center(b)[1]))
    cols: list[list[dict]] = []
    current_col = [by_right[0]]
    col_left = by_right[0]["bbox"][0]

    for box in by_right[1:]:
        x1, x2 = box["bbox"][0], box["bbox"][2]
        if x2 >= col_left:
            current_col.append(box)
            col_left = min(col_left, x1)
        else:
            cols.append(current_col)
            current_col = [box]
            col_left = x1
    cols.append(current_col)

    ordered: list[dict] = []
    for col in cols:
        ordered.extend(
            sorted(col, key=lambda b: (_box_center(b)[1], -_box_center(b)[0]))
        )
    return ordered


def _sort_bubbles_within_region(text_boxes: list[dict]) -> list[dict]:
    """Page-level fallback when no panel boxes are provided: Y-overlap bands, right-to-left."""
    if len(text_boxes) <= 1:
        return list(text_boxes)

    by_top = sorted(text_boxes, key=lambda b: (b["bbox"][1], -_box_center(b)[0]))
    bands: list[list[dict]] = []
    current_band = [by_top[0]]
    band_bottom = by_top[0]["bbox"][3]

    for box in by_top[1:]:
        y1, y2 = box["bbox"][1], box["bbox"][3]
        if y1 <= band_bottom:
            current_band.append(box)
            band_bottom = max(band_bottom, y2)
        else:
            bands.append(current_band)
            current_band = [box]
            band_bottom = y2
    bands.append(current_band)

    ordered: list[dict] = []
    for band in bands:
        ordered.extend(
            sorted(band, key=lambda b: (-_box_center(b)[0], _box_center(b)[1]))
        )
    return ordered


def _smart_sort_text_boxes(
    text_boxes: list[dict],
    image_width: int = 800,
    image_height: int = 1000,
    panel_boxes: list[dict] | None = None,
):
    """
    Sort text boxes using manga reading conventions:
    1. If panel boxes are available, order panels via recursive XY-cut (top-to-bottom, right-to-left)
       and assign each text box to its best-matching panel (max overlap, falling back to nearest panel).
    2. Within each panel, group horizontally overlapping bubbles into vertical columns sorted
       right-to-left, and top-to-bottom within each column.
    3. If no panel boxes are given, fall back to page-level Y-overlap bands sorted right-to-left.
    """
    if not text_boxes:
        return []

    if not panel_boxes:
        return _sort_bubbles_within_region(text_boxes)

    ordered_panels = _sort_panels_manga_order(panel_boxes)
    buckets: list[list[dict]] = [[] for _ in ordered_panels]

    for box in text_boxes:
        bbox = box["bbox"]
        overlaps = [_intersection_area(bbox, p["bbox"]) for p in ordered_panels]
        max_overlap = max(overlaps)
        if max_overlap > 0.0:
            panel_idx = overlaps.index(max_overlap)
        else:
            # Prefer panels in the same horizontal band (Y-overlap) before pure nearest distance,
            # so an unframed bubble doesn't get pulled up into the panel row above it.
            y_overlap_indices = [
                i for i, p in enumerate(ordered_panels)
                if min(bbox[3], p["bbox"][3]) > max(bbox[1], p["bbox"][1])
            ]
            candidates = y_overlap_indices or list(range(len(ordered_panels)))
            panel_idx = min(
                candidates,
                key=lambda i: _box_distance_sq(bbox, ordered_panels[i]["bbox"]),
            )
        buckets[panel_idx].append(box)

    ordered: list[dict] = []
    for bucket in buckets:
        ordered.extend(_sort_bubbles_in_panel(bucket))
    return ordered


def run_prototype(
    image_path: str | Path,
    model_path: str | Path,
    conf: float = 0.25,
    output_dir: str | Path = "outputs",
    translator_model: str = "qwen2.5vl:7b",
    ollama_host: str = "http://localhost:11434",
    compare_text_only: bool = False,
    annotation_path: str | Path = REPO_ROOT / "open-mantra-dataset" / "annotation.json",
):
    image_path = Path(image_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    detector = MangaDetector(model_path)
    detect_conf = min(conf, 0.25)
    detected = detector.detect(image_path, conf=detect_conf)
    
    # Keep panels even when the user raises the text confidence threshold.
    page_image = Image.open(image_path).convert("RGB")
    panel_boxes = [box for box in detected if box["label"] == "panel"]
    text_boxes = _smart_sort_text_boxes(
        [
            box for box in detected
            if box["label"] == "text" and box.get("confidence", 1.0) >= conf
        ],
        image_width=page_image.width,
        image_height=page_image.height,
        panel_boxes=panel_boxes,
    )

    if not text_boxes:
        raise ValueError(f"No text boxes detected in {image_path}")

    ocr = MangaOCR()
    ocr_results = []

    for idx, box in enumerate(text_boxes):
        x1, y1, x2, y2 = [float(v) for v in box["bbox"]]
        crop = page_image.crop((max(0, x1), max(0, y1), min(page_image.width, x2), min(page_image.height, y2)))
        text = ocr.extract_text_from_image(crop)
        ocr_results.append(
            {
                "index": idx,
                "label": "text",
                "bbox": [x1, y1, x2, y2],
                "text": text,
                "confidence": box["confidence"],
            }
        )

    context_builder = ContextBuilder(output_dir / "contexts")
    context_data = context_builder.save_context_json(image_path, ocr_results, output_dir / "context.json")

    translator = OllamaVisionTranslator(
        model=translator_model,
        host=ollama_host,
        target_language="English",
    )
    if compare_text_only:
        text_only_translations = load_annotation_texts_for_image(
            annotation_path,
            image_path,
        )
        for item in text_only_translations:
            item["translated_text"] = translator.translate_text_only(item["source_text"])
            if not item["translated_text"]:
                raise ValueError(
                    f"Text-only translation was empty for annotation bubble {item['index']}."
                )
        with open(output_dir / "text_only_translation.json", "w", encoding="utf-8") as f:
            json.dump(text_only_translations, f, ensure_ascii=False, indent=2)
    else:
        text_only_translations = []

    scene_summary = translator.summarize_scene(image_path, [item["text"] for item in context_data])
    for item in context_data:
        item["scene_summary"] = scene_summary

    translated = translator.translate_batch(
        context_data,
        allow_text_fallback=not compare_text_only,
    )

    with open(output_dir / "translation.json", "w", encoding="utf-8") as f:
        json.dump(translated, f, ensure_ascii=False, indent=2)

    return {
        "ocr_results": ocr_results,
        "context": context_data,
        "translation": translated,
        "text_only_translation": text_only_translations,
    }


def main():
    parser = argparse.ArgumentParser(description="Run the manga translation prototype pipeline.")
    parser.add_argument("--image", default=r"open-mantra-dataset\images\balloon_dream\ja\010.jpg", help="Manga page image path.")
    parser.add_argument("--model", default="manga_panel_detector_fp32.pt", help="YOLO model path.")
    parser.add_argument("--conf", type=float, default=0.25, help="Detection confidence threshold.")
    parser.add_argument("--output-dir", default="outputs", help="Directory for generated results.")
    parser.add_argument("--translator-model", default="qwen2.5vl:7b", help="Ollama translation model.")
    parser.add_argument("--ollama-host", default="http://localhost:11434", help="Ollama server URL.")
    parser.add_argument(
        "--annotation",
        default=str(REPO_ROOT / "open-mantra-dataset" / "annotation.json"),
        help="Annotation JSON used to align text-only translations with references.",
    )
    parser.add_argument(
        "--compare-text-only",
        action="store_true",
        help="Also translate annotation Japanese text without images or context.",
    )
    args = parser.parse_args()

    run_output_dir = create_run_output_dir(args.output_dir, args.image)
    print(f"Run output directory: {run_output_dir}", flush=True)
    result = run_prototype(
        args.image,
        args.model,
        conf=args.conf,
        output_dir=run_output_dir,
        translator_model=args.translator_model,
        ollama_host=args.ollama_host,
        compare_text_only=args.compare_text_only,
        annotation_path=args.annotation,
    )
    for item in result["translation"]:
        print(f"{item['index']}: {item['source_text']} -> {item['translated_text']}")
        if args.compare_text_only:
            print("   text-only results are saved in text_only_translation.json")


if __name__ == "__main__":
    main()
