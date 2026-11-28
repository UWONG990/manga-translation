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


def _smart_sort_text_boxes(text_boxes: list[dict], image_width: int = 800, image_height: int = 1000):
    """
    Sort text boxes using manga reading conventions:
    1. Group into vertical regions (top/middle/bottom) by y-coordinate
    2. Within each region, sort right-to-left by x-coordinate (typical manga reading order)
    3. Within same x-column, sort top-to-bottom by y-coordinate
    """
    if not text_boxes:
        return []
    
    def get_bbox_center_y(box):
        return box["bbox"][1] + (box["bbox"][3] - box["bbox"][1]) / 2
    
    def get_bbox_center_x(box):
        return box["bbox"][0] + (box["bbox"][2] - box["bbox"][0]) / 2
    
    # Group into rough vertical bands (regions with similar y-coordinates)
    sorted_by_y = sorted(text_boxes, key=get_bbox_center_y)
    
    regions = []
    current_region = [sorted_by_y[0]]
    current_y_center = get_bbox_center_y(sorted_by_y[0])
    
    for box in sorted_by_y[1:]:
        box_y = get_bbox_center_y(box)
        # Group boxes within ~150px vertically (tolerance for multi-line text)
        if abs(box_y - current_y_center) < 150:
            current_region.append(box)
        else:
            if current_region:
                regions.append(current_region)
            current_region = [box]
            current_y_center = box_y
    if current_region:
        regions.append(current_region)
    
    # Within each region, apply manga reading order: right-to-left, then top-to-bottom
    ordered = []
    for region in regions:
        # Sort by x descending (right-to-left), then by y ascending (top-to-bottom)
        region_sorted = sorted(region, key=lambda b: (-get_bbox_center_x(b), get_bbox_center_y(b)))
        ordered.extend(region_sorted)
    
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
    detected = detector.detect(image_path, conf=conf)
    
    # Get image dimensions for smarter sorting
    page_image = Image.open(image_path).convert("RGB")
    text_boxes = _smart_sort_text_boxes(
        [box for box in detected if box["label"] == "text"],
        image_width=page_image.width,
        image_height=page_image.height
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
        item["context_summary"] = (
            item.get("context_summary", "")
            + f"\nScene summary: {scene_summary}"
        )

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
