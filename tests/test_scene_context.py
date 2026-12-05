import base64
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import requests
from PIL import Image

from src.pipeline.prototype_pipeline import (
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


if __name__ == "__main__":
    unittest.main()
