import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import requests

from src.evaluation.batch_evaluate import find_translation_file
from src.pipeline.batch_text_only_translation import batch_translate_text_only
from src.translation.translator import OllamaVisionTranslator


class FakeTranslator:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def translate_text_only(self, text: str) -> str:
        self.calls.append(text)
        return f"EN({text})"


def _sample_annotations() -> list[dict]:
    return [
        {
            "book_title": "book_a",
            "pages": [
                {
                    "page_index": 1,
                    "image_paths": {"ja": "images/book_a/ja/000.jpg"},
                    "text": [
                        {"text_ja": "こんにちは", "text_en": "Hello"},
                        {"text_ja": "ありがとう", "text_en": "Thank you"},
                    ],
                },
                {
                    "page_index": 2,
                    "image_paths": {"ja": "images/book_a/ja/001.jpg"},
                    "text": [],
                },
            ],
        },
        {
            "book_title": "book_b",
            "pages": [
                {
                    "page_index": 1,
                    "image_paths": {"ja": "images/book_b/ja/000.jpg"},
                    "text": [
                        {"text_ja": "さようなら", "text_en": "Goodbye"},
                        {"text_ja": "", "text_en": "!!"},
                    ],
                }
            ],
        },
    ]


def test_batch_translate_all_books_and_resume(tmp_path: Path) -> None:
    annotation_path = tmp_path / "annotation.json"
    annotation_path.write_text(
        json.dumps(_sample_annotations(), ensure_ascii=False),
        encoding="utf-8",
    )
    output_dir = tmp_path / "out"

    translator = FakeTranslator()
    result = batch_translate_text_only(
        annotation_path=annotation_path,
        output_dir=output_dir,
        translator=translator,
    )

    assert result["stats"]["books_processed"] == 2
    assert result["stats"]["pages_translated"] == 2
    assert result["stats"]["pages_skipped_empty"] == 1
    assert result["stats"]["bubbles_translated"] == 3
    assert translator.calls == ["こんにちは", "ありがとう", "さようなら"]

    # Compatible with BLEURT / COMET-QE batch evaluator lookup
    found_a = find_translation_file(output_dir, "book_a", "000.jpg")
    found_b = find_translation_file(output_dir, "book_b", "000.jpg")
    assert found_a == output_dir / "book_a_000" / "text_only_translation.json"
    assert found_b == output_dir / "book_b_000" / "text_only_translation.json"

    page_a = json.loads(found_a.read_text(encoding="utf-8"))
    assert page_a == [
        {
            "index": 0,
            "source_text": "こんにちは",
            "reference_text": "Hello",
            "translated_text": "EN(こんにちは)",
        },
        {
            "index": 1,
            "source_text": "ありがとう",
            "reference_text": "Thank you",
            "translated_text": "EN(ありがとう)",
        },
    ]

    combined = json.loads((output_dir / "annotation_translated.json").read_text(encoding="utf-8"))
    assert combined[0]["pages"][0]["text"][0]["text_en"] == "EN(こんにちは)"
    assert combined[1]["pages"][0]["text"][0]["text_en"] == "EN(さようなら)"
    assert combined[1]["pages"][0]["text"][1]["text_en"] == ""

    # Re-running without overwrite should resume from checkpoints with 0 new calls
    translator2 = FakeTranslator()
    resumed = batch_translate_text_only(
        annotation_path=annotation_path,
        output_dir=output_dir,
        translator=translator2,
    )
    assert translator2.calls == []
    assert resumed["stats"]["pages_resumed"] == 2
    assert resumed["stats"]["bubbles_resumed"] == 3

    # Re-running with overwrite should re-translate
    translator3 = FakeTranslator()
    overwritten = batch_translate_text_only(
        annotation_path=annotation_path,
        output_dir=output_dir,
        book_name="book_b",
        overwrite=True,
        translator=translator3,
    )
    assert translator3.calls == ["さようなら"]
    assert overwritten["stats"]["books_processed"] == 1
    assert overwritten["stats"]["pages_translated"] == 1


def test_chat_sets_num_predict_and_retries_on_timeout() -> None:
    translator = OllamaVisionTranslator(model="qwen2.5vl:7b")
    recorded_payloads: list[dict] = []

    ok_response = MagicMock()
    ok_response.raise_for_status.return_value = None
    ok_response.json.return_value = {"message": {"content": '{"translation": "What?!"}'}}

    def fake_post(url, json, timeout):
        recorded_payloads.append(json)
        if len(recorded_payloads) == 1:
            raise requests.ReadTimeout("read timed out")
        return ok_response

    with patch("src.translation.translator.requests.post", side_effect=fake_post):
        result = translator.translate_text_only("ーー!?")

    assert result == "What?!"
    assert len(recorded_payloads) == 2
    assert recorded_payloads[0]["options"]["temperature"] == 0.0
    assert recorded_payloads[0]["options"]["num_predict"] == 256
    assert recorded_payloads[0]["options"]["repeat_penalty"] == 1.1
    assert recorded_payloads[1]["options"]["temperature"] == 0.2
