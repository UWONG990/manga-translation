import base64
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import requests
from PIL import Image

from src.pipeline.prototype_pipeline import (
    _smart_sort_text_boxes,
    create_run_output_dir,
    load_annotation_texts_for_image,
    run_prototype,
)
from src.translation.translator import OllamaVisionTranslator


class SceneContextTranslatorTest(unittest.TestCase):
    def test_punctuation_only_dialogue_is_preserved_without_model_request(self):
        translator = OllamaVisionTranslator(model="qwen2.5vl:7b")

        def unexpected_chat(model, payload):
            self.fail("Punctuation-only dialogue should not be sent to the model.")

        translator._chat = unexpected_chat

        for source in ("・・・・・・", "?", "!"):
            self.assertEqual(
                translator.translate(source, scene_summary="A family scene."),
                source,
            )
        for source in ("……！？", "?!"):
            self.assertEqual(translator.translate_text_only(source), source)

    def test_text_only_results_are_saved_before_context_failure(self):
        events = []

        class FakeDetector:
            def __init__(self, model_path):
                pass

            def detect(self, image_path, conf):
                return [
                    {
                        "label": "text",
                        "bbox": [0, 0, 10, 10],
                        "confidence": 1.0,
                    }
                ]

        class FakeOCR:
            def extract_text_from_image(self, image):
                return "OCR source"

        class FakeContextBuilder:
            def __init__(self, output_dir):
                pass

            def save_context_json(self, image_path, ocr_results, output_path):
                return [
                    {
                        "index": 0,
                        "bbox": [0, 0, 10, 10],
                        "text": "OCR source",
                        "page_image": str(image_path),
                        "crop_path": "crop.png",
                        "context_summary": "",
                    }
                ]

        class FakeTranslator:
            def __init__(self, **kwargs):
                pass

            def translate_text_only(self, text):
                events.append("text_only")
                return "Text-only candidate"

            def summarize_scene(self, page_image, page_texts):
                events.append("context")
                raise requests.HTTPError("context request failed")

        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            image_path = root / "images" / "sample_book" / "ja" / "001.jpg"
            image_path.parent.mkdir(parents=True)
            Image.new("RGB", (20, 20)).save(image_path)
            annotation_path = root / "annotation.json"
            annotation_path.write_text(
                json.dumps(
                    [
                        {
                            "book_title": "sample_book",
                            "pages": [
                                {
                                    "image_paths": {
                                        "ja": "images/sample_book/ja/001.jpg"
                                    },
                                    "text": [
                                        {
                                            "text_ja": "日本語",
                                            "text_en": "Reference",
                                        }
                                    ],
                                }
                            ],
                        }
                    ],
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            output_dir = root / "output"

            with (
                patch("src.pipeline.prototype_pipeline.MangaDetector", FakeDetector),
                patch("src.pipeline.prototype_pipeline.MangaOCR", FakeOCR),
                patch("src.pipeline.prototype_pipeline.ContextBuilder", FakeContextBuilder),
                patch("src.pipeline.prototype_pipeline.OllamaVisionTranslator", FakeTranslator),
            ):
                with self.assertRaisesRegex(requests.HTTPError, "context request failed"):
                    run_prototype(
                        image_path=image_path,
                        model_path="detector.pt",
                        output_dir=output_dir,
                        compare_text_only=True,
                        annotation_path=annotation_path,
                    )

            saved_text_only = json.loads(
                (output_dir / "text_only_translation.json").read_text(encoding="utf-8")
            )

        self.assertEqual(events, ["text_only", "context"])
        self.assertEqual(saved_text_only[0]["translated_text"], "Text-only candidate")

    def test_each_run_gets_a_unique_page_output_directory(self):
        with TemporaryDirectory() as temp_dir:
            output_root = Path(temp_dir)
            image_path = Path("images") / "sample_book" / "ja" / "010.jpg"

            first = create_run_output_dir(output_root, image_path)
            second = create_run_output_dir(output_root, image_path)

            self.assertNotEqual(first, second)
            self.assertEqual(first.parent.parent, second.parent.parent)
            self.assertEqual(first.name, "sample_book_010")
            self.assertTrue(first.is_dir())
            self.assertTrue(second.is_dir())

    def test_annotation_texts_are_aligned_to_english_references(self):
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            annotation_path = root / "annotation.json"
            annotation_path.write_text(
                json.dumps(
                    [
                        {
                            "book_title": "sample_book",
                            "pages": [
                                {
                                    "image_paths": {
                                        "ja": "images/sample_book/ja/001.jpg"
                                    },
                                    "text": [
                                        {
                                            "text_ja": "日本語一",
                                            "text_en": "English one",
                                        },
                                        {
                                            "text_ja": "日本語二",
                                            "text_en": "",
                                        },
                                        {
                                            "text_ja": "日本語三",
                                            "text_en": "English three",
                                        },
                                    ],
                                }
                            ],
                        }
                    ],
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            result = load_annotation_texts_for_image(
                annotation_path,
                root / "images" / "sample_book" / "ja" / "001.jpg",
            )

        self.assertEqual(
            result,
            [
                {
                    "index": 0,
                    "source_text": "日本語一",
                    "reference_text": "English one",
                },
                {
                    "index": 2,
                    "source_text": "日本語三",
                    "reference_text": "English three",
                },
            ],
        )

    def test_text_only_translation_sends_no_images_or_context(self):
        captured = {}

        def fake_chat(self, model, payload):
            captured["model"] = model
            captured["payload"] = payload
            return {"message": {"content": "What is this?"}}

        translator = OllamaVisionTranslator(model="qwen2.5vl:7b")
        translator._chat = fake_chat.__get__(translator, OllamaVisionTranslator)

        result = translator.translate_text_only("これは何？")

        self.assertEqual(result, "What is this?")
        self.assertEqual(captured["model"], "qwen2.5vl:7b")
        message = captured["payload"]["messages"][0]
        self.assertEqual(message["content"].count("これは何？"), 1)
        self.assertNotIn("images", message)
        self.assertNotIn("Context:", message["content"])

    def test_comparison_mode_does_not_fallback_to_a_different_model(self):
        def failing_chat(self, model, payload):
            raise requests.ConnectionError("model request failed")

        translator = OllamaVisionTranslator(model="qwen2.5vl:7b")
        translator._chat = failing_chat.__get__(translator, OllamaVisionTranslator)
        translator._encode_image = lambda image_path: "encoded-image"

        with self.assertRaises(requests.ConnectionError):
            translator.translate(
                "こんにちは",
                image_path="bubble.png",
                allow_text_fallback=False,
            )

    def test_translate_batch_uses_page_and_bubble_images(self):
        captured = {}

        def fake_chat(self, model, payload):
            captured["model"] = model
            captured["payload"] = payload
            return {"message": {"content": "translated"}}

        def fake_encode(self, image_path):
            return base64.b64encode(b"fake-image-bytes").decode("utf-8")

        translator = OllamaVisionTranslator(model="qwen2.5vl:7b")
        translator._chat = fake_chat.__get__(translator, OllamaVisionTranslator)
        translator._encode_image = fake_encode.__get__(translator, OllamaVisionTranslator)

        contexts = [
            {
                "index": 0,
                "bbox": [0, 0, 10, 10],
                "text": "hello",
                "context_summary": "some context",
                "crop_path": "crop.png",
                "page_image": "page.png",
            }
        ]

        result = translator.translate_batch(contexts)

        self.assertEqual(result[0]["translated_text"], "translated")
        self.assertEqual(captured["payload"]["messages"][0]["images"][0], base64.b64encode(b"fake-image-bytes").decode("utf-8"))
        self.assertEqual(len(captured["payload"]["messages"][0]["images"]), 2)

    def test_translate_uses_structured_json_format_and_extracts_translation(self):
        captured = {}

        def fake_chat(self, model, payload):
            captured["payload"] = payload
            return {"message": {"content": '{"translation": "Excuse me!"}'}}

        translator = OllamaVisionTranslator(model="qwen2.5vl:7b")
        translator._chat = fake_chat.__get__(translator, OllamaVisionTranslator)

        summary = "A customer enters a shop."
        result = translator.translate(
            "すみませ！",
            context=f"Bubble metadata.\nScene summary: {summary}",
            scene_summary=summary,
        )

        self.assertEqual(result, "Excuse me!")
        self.assertEqual(captured["payload"]["format"]["required"], ["translation"])
        self.assertEqual(captured["payload"]["messages"][0]["content"].count(summary), 1)

    def test_translate_strips_verbose_fallback_meta_commentary(self):
        def fake_chat(self, model, payload):
            return {
                "message": {
                    "content": (
                        'I\'m sorry, but you\'ve provided "すみませ！". '
                        'Final translation: "Pardon me!"'
                    )
                }
            }

        translator = OllamaVisionTranslator(model="qwen2.5vl:7b")
        translator._chat = fake_chat.__get__(translator, OllamaVisionTranslator)

        self.assertEqual(translator.translate("すみませ！"), "Pardon me!")

    def test_panel_aware_sort_preserves_tencho_isoro_reading_order(self):
        panels = [
            {"label": "panel", "bbox": [526, 85, 761, 370]},   # top-right
            {"label": "panel", "bbox": [62, 85, 514, 372]},    # top-left
            {"label": "panel", "bbox": [60, 390, 763, 695]},   # middle
            {"label": "panel", "bbox": [400, 701, 780, 1156]}, # bottom-right
            {"label": "panel", "bbox": [63, 713, 392, 1087]},  # bottom-left
        ]
        # Exact text boxes from tencho_isoro/ja/003.jpg in shuffled order
        boxes = [
            {"id": "4_food", "label": "text", "bbox": [76.76, 132.99, 142.03, 307.93]},
            {"id": "3_really", "label": "text", "bbox": [418.13, 225.99, 437.39, 303.45]},
            {"id": "1_dots", "label": "text", "bbox": [709.15, 61.75, 725.52, 96.57]},
            {"id": "2_work", "label": "text", "bbox": [504.82, 103.9, 546.44, 240.05]},
            {"id": "9_rest", "label": "text", "bbox": [79.31, 861.21, 108.9, 966.55]},
            {"id": "8_tomorrow", "label": "text", "bbox": [80.14, 737.7, 142.26, 835.58]},
            {"id": "7_help", "label": "text", "bbox": [307.82, 746.3, 440.17, 852.02]},
            {"id": "6_mel", "label": "text", "bbox": [105.44, 510.15, 124.3, 606.56]},
            {"id": "5_name", "label": "text", "bbox": [184.87, 432.79, 278.21, 550.72]},
            {"id": "4b_savior", "label": "text", "bbox": [622.34, 444.3, 738.22, 629.13]},
        ]

        ordered = _smart_sort_text_boxes(boxes, panel_boxes=panels)
        self.assertEqual(
            [item["id"] for item in ordered],
            [
                "1_dots",
                "2_work",
                "3_really",
                "4_food",
                "4b_savior",
                "5_name",
                "6_mel",
                "7_help",
                "8_tomorrow",
                "9_rest",
            ],
        )

    def test_panel_aware_sort_handles_tall_right_and_stacked_left_panels(self):
        panels = [
            {"label": "panel", "bbox": [410, 20, 780, 620]},  # tall right
            {"label": "panel", "bbox": [20, 20, 390, 300]},   # top-left
            {"label": "panel", "bbox": [20, 320, 390, 620]},  # bottom-left
        ]
        boxes = [
            {"id": "bottom_left", "label": "text", "bbox": [100, 400, 180, 480]},
            {"id": "top_left", "label": "text", "bbox": [100, 80, 180, 160]},
            {"id": "tall_right_low", "label": "text", "bbox": [500, 450, 580, 530]},
            {"id": "tall_right_high", "label": "text", "bbox": [650, 80, 730, 160]},
        ]

        ordered = _smart_sort_text_boxes(boxes, panel_boxes=panels)
        self.assertEqual(
            [item["id"] for item in ordered],
            ["tall_right_high", "tall_right_low", "top_left", "bottom_left"],
        )

    def test_panel_sort_reads_right_to_left_before_top_to_bottom_within_panel(self):
        # Exact middle-left panel layout from tencho_isoro/ja/008.jpg:
        # "うえ?!" sits lower-right while "もうこんなじかん!?" sits upper-left in the same panel.
        panels = [
            {"label": "panel", "bbox": [62.37, 375.46, 479.48, 783.6]},
        ]
        boxes = [
            {"id": "4_time", "label": "text", "bbox": [97.3, 419.44, 143.71, 525.49]},
            {"id": "3_what", "label": "text", "bbox": [387.59, 633.7, 420.22, 731.97]},
        ]

        ordered = _smart_sort_text_boxes(boxes, panel_boxes=panels)
        self.assertEqual([item["id"] for item in ordered], ["3_what", "4_time"])

    def test_unframed_bubble_prefers_same_row_panel_over_panel_above(self):
        # Simulates tencho_isoro/ja/031.jpg if the middle-right panel is missing:
        # "店長のごはん" (y=368..424) should stay in the middle row, not get pulled into top-right.
        panels = [
            {"label": "panel", "bbox": [282.75, 82.57, 759.64, 326.52]},   # top-right
            {"label": "panel", "bbox": [62.68, 83.65, 295.38, 326.81]},    # top-left
            {"label": "panel", "bbox": [206.41, 342.39, 440.94, 751.75]},  # middle-center
        ]
        boxes = [
            {"id": "0_really", "label": "text", "bbox": [721.46, 150.32, 738.95, 227.13]},
            {"id": "1_tasty", "label": "text", "bbox": [544.02, 97.01, 584.17, 192.26]},
            {"id": "2_boku", "label": "text", "bbox": [94.65, 213.54, 111.6, 269.56]},
            {"id": "3_gohan", "label": "text", "bbox": [626.17, 368.0, 667.66, 423.54]},
            {"id": "4_everyday", "label": "text", "bbox": [350.02, 627.7, 427.01, 767.37]},
        ]

        ordered = _smart_sort_text_boxes(boxes, panel_boxes=panels)
        self.assertEqual(
            [item["id"] for item in ordered],
            ["0_really", "1_tasty", "2_boku", "3_gohan", "4_everyday"],
        )

    def test_slanted_gutter_panels_preserve_tojime_no_siora_reading_order(self):
        # Exact bottom-half panels from tojime_no_siora/ja/026.jpg where a slanted gutter
        # makes the bottom-left-right panel (P5) slightly overlap the tall right panel (P4).
        panels = [
            {"label": "panel", "bbox": [424.87, 586.81, 754.69, 1167.04]},  # tall right (5, 6)
            {"label": "panel", "bbox": [0.0, 587.15, 426.0, 802.55]},       # middle-left (7, 8)
            {"label": "panel", "bbox": [298.84, 814.8, 460.73, 1169.95]},   # bottom-left-right (9)
            {"label": "panel", "bbox": [158.11, 812.74, 288.01, 1169.29]},  # bottom-left-mid
            {"label": "panel", "bbox": [0.0, 814.65, 148.01, 1169.65]},     # bottom-left-left (10)
        ]
        boxes = [
            {"id": "5", "label": "text", "bbox": [690.6, 615.63, 735.44, 741.0]},
            {"id": "6", "label": "text", "bbox": [484.12, 975.36, 529.91, 1077.99]},
            {"id": "7", "label": "text", "bbox": [331.57, 604.13, 401.25, 768.62]},
            {"id": "8", "label": "text", "bbox": [37.49, 608.44, 109.56, 733.33]},
            {"id": "9", "label": "text", "bbox": [397.43, 839.55, 416.23, 941.79]},
            {"id": "10", "label": "text", "bbox": [77.17, 1048.7, 97.22, 1086.71]},
        ]

        ordered = _smart_sort_text_boxes(boxes, panel_boxes=panels)
        self.assertEqual([item["id"] for item in ordered], ["5", "6", "7", "8", "9", "10"])


if __name__ == "__main__":
    unittest.main()
