# Manga Translation Evaluation Framework

This document describes the evaluation system for assessing the quality of manga translations.

## Overview

The evaluation system includes:

1. **Single-Page Evaluation** (`evaluate_page.py`) - Evaluate a single translated page
2. **Batch Evaluation** (`batch_evaluate.py`) - Evaluate multiple pages from a book
3. **Batch Processing Pipeline** (`batch_pipeline.py`) - Process and evaluate multiple pages end-to-end
4. **Advanced Metrics** (`evaluate_advanced_metrics.py`) - Score UI translations with COMET-QE and M-Prometheus

## Metrics

The single-page and batch evaluators use **BLEURT** to score each candidate
translation against its reference. BLEURT scores are learned similarity scores;
they are not BLEU percentages and should not be interpreted as a percentage.

Install the optional dependency and point `BLEURT_CHECKPOINT` to an extracted
BLEURT checkpoint directory (the library cannot load the checkpoint ZIP
directly):

```powershell
pip install -r requirements-bleurt.txt
$env:BLEURT_CHECKPOINT = "D:\models\BLEURT-20"
```

### Metric Output

Each evaluation returns:
- `metric`: `BLEURT`
- `scores`: List of per-sentence BLEURT scores
- `mean`: Average BLEURT score
- `std`: Standard deviation of scores
- `min/max`: Range of scores

### COMET-QE and M-Prometheus Direct Assessment

The advanced evaluator runs COMET-QE on Japanese source and English candidate
text, and M-Prometheus direct assessment on the same pair plus the English
reference when available. It matches UI folders named
`<book_title>_<page_number>/translation.json` to pages in the annotation file.
Candidate and reference entries are paired by their order, so pages with
different counts should be interpreted cautiously.

Use an isolated Python 3.10 environment on a drive with about 15–20 GB free
for the environment and model caches. Install CUDA-enabled PyTorch first, then
the optional evaluation dependencies. These commands use `E:` as an example;
change `$EvalEnv` and `$env:HF_HOME` if another drive has more free space:

```powershell
$EvalEnv = "E:\manga-translation-eval-env"
$env:HF_HOME = "E:\manga-translation-hf-cache"
New-Item -ItemType Directory -Force $env:HF_HOME, "E:\manga-translation-pip-cache", "E:\manga-translation-temp" | Out-Null
$env:PIP_CACHE_DIR = "E:\manga-translation-pip-cache"
$env:TEMP = "E:\manga-translation-temp"
$env:TMP = $env:TEMP
py -3.10 -m venv $EvalEnv
& "$EvalEnv\Scripts\python.exe" -m pip install --upgrade pip
& "$EvalEnv\Scripts\python.exe" -m pip install torch --index-url https://download.pytorch.org/whl/cu128
& "$EvalEnv\Scripts\python.exe" -m pip install -r requirements-advanced-eval.txt
```

The default COMET-QE model (`Unbabel/wmt20-comet-qe-da`) is public and lists
Japanese among its supported languages. It is an older, noisy metric intended
for comparing translations of the same source, not for interpreting scores as
absolute quality. The newer `Unbabel/wmt22-cometkiwi-da` model is also
available with `--qe-model`, but requires accepting its Hugging Face model
conditions and authenticating locally with `hf auth login`. Do not put an
access token in the script or command arguments.

Run COMET-QE and the judge as separate commands so each writes its own result
file and the large models are not loaded together:

```powershell
& "$EvalEnv\Scripts\python.exe" src\evaluation\evaluate_advanced_metrics.py `
  --book "balloon_dream" `
  --translation-dir "outputs\ui" `
  --annotation "open-mantra-dataset\annotation.json" `
  --output "outputs\ui\comet_qe_results.json" `
  --skip-judge

& "$EvalEnv\Scripts\python.exe" src\evaluation\evaluate_advanced_metrics.py `
  --book "balloon_dream" `
  --translation-dir "outputs\ui" `
  --annotation "open-mantra-dataset\annotation.json" `
  --output "outputs\ui\m_prometheus_results.json" `
  --skip-comet-qe
```

M-Prometheus loads in 4-bit mode and requires CUDA, plus free system RAM during
checkpoint loading. On the current machine its 3B checkpoint failed to load
with about 3.3 GB of free system RAM; close memory-heavy applications before
retrying. Use `--skip-comet-qe` or `--skip-judge` to run only one metric.
COMET-QE scores are not percentages; M-Prometheus scores are rubric-based
judgments, not objective measurements.
The current evaluator uses direct assessment because each source has only one
candidate translation. Pairwise comparison should wait until there is another
translation of the same source.

## Usage

### 1. Single-Page Evaluation

Evaluate a single translated page against ground truth:

```bash
python src/evaluation/evaluate_page.py \
  --image "000.jpg" \
  --translation "outputs/translation.json" \
  --annotation "open-mantra-dataset/annotation.json"
```

**Output Example:**
```json
{
  "image": "000.jpg",
  "num_bubbles": 6,
  "num_references": 6,
  "metric": "BLEURT",
  "scores": [0.0, 0.0],
  "mean": 0.0,
  "std": 0.0,
  "min": 0.0,
  "max": 0.0
}
```

### 2. Batch Evaluation

Evaluate multiple pages from a book:

```bash
python src/evaluation/batch_evaluate.py \
  --book "balloon_dream" \
  --annotation "open-mantra-dataset/annotation.json" \
  --translation-dir "batch_outputs/translations" \
  --max-pages 10 \
  --output "evaluation_results.json"
```

**Features:**
- Automatically discovers pages from annotation file
- Matches flat `NNN_translation.json` files and UI folders named
  `<book_title>_NNN/translation.json` to page images
- Aggregates statistics across all pages
- Saves detailed per-page results to JSON

**Output Structure:**
```json
{
  "book_name": "balloon_dream",
  "pages_evaluated": 10,
  "total_pages": 38,
  "stats": {
    "mean_bleurt": 0.234,
    "std_bleurt": 0.085,
    "min_bleurt": 0.0,
    "max_bleurt": 0.421,
    "median_bleurt": 0.125
  },
  "page_results": [
    {
      "page_index": 0,
      "image": "000.jpg",
      "num_bubbles": 6,
      "mean": 0.0
    },
    ...
  ]
}
```

### 3. End-to-End Batch Processing

Process multiple pages through the complete pipeline:

```bash
python src/pipeline/batch_pipeline.py \
  --book "balloon_dream" \
  --annotation "open-mantra-dataset/annotation.json" \
  --images "open-mantra-dataset/images" \
  --model "manga_panel_detector_fp32.pt" \
  --output "batch_outputs" \
  --max-pages 5 \
  --conf 0.3
```

**Processing Stages:**
1. Detection + OCR + Context building + Translation
2. Inpainting (remove original text)
3. Typesetting (add translated text)

**Output Structure:**
```
batch_outputs/
├── translations/          # JSON files with translations
│   ├── 000_translation.json
│   ├── 001_translation.json
│   └── ...
├── inpainted/             # Images with text removed
├── typeset/               # Final typeset pages
└── stage1_*/stage2_*/     # Intermediate results
```

**After Batch Processing, Run Evaluation:**
```bash
python src/evaluation/batch_evaluate.py \
  --book "balloon_dream" \
  --translation-dir "batch_outputs/translations" \
  --annotation "open-mantra-dataset/annotation.json" \
  --output "evaluation_results.json"
```

## Annotation Format

The annotation.json file contains:

```json
[
  {
    "book_title": "balloon_dream",
    "pages": [
      {
        "page_index": 1,
        "image_paths": {"ja": "images/balloon_dream/ja/000.jpg"},
        "text": [
          {
            "x": 655, "y": 103, "w": 77, "h": 253,
            "text_ja": "夢の翼は",
            "text_en": "the wings of dreams,",
            "text_zh": "夢之翼"
          },
          ...
        ]
      },
      ...
    ]
  }
]
```

## Translation Format

The translation.json file from the pipeline contains:

```json
[
  {
    "index": 0,
    "bbox": [668.63, 109.05, 725.71, 349.84],
    "source_text": "夢の翼は",
    "translated_text": "The wings of dreams.",
    "scene_summary": "...",
    "crop_path": "outputs/contexts/text_0.png",
    "page_image": "open-mantra-dataset/images/balloon_dream/ja/000.jpg"
  },
  ...
]
```

## Improving Evaluation

### Current Limitations
- BLEURT scores depend on the checkpoint used; compare systems with the same checkpoint.
- Scores are not percentages and should not be compared directly with BLEU.
- COMET-QE and M-Prometheus require their model dependencies and model downloads; M-Prometheus direct assessment for Japanese-to-English manga is experimental.

### Recommended Next Steps

1. **Add Multiple Metrics:**
   - chrF (character-level F-score from SacreBLEU)
   - TER (Translation Edit Rate)
   - METEOR (semantic similarity)

2. **LLM-as-a-Judge:**
   - Use Ollama qwen2.5:7b to score translations on:
     - Fluency (readability in English)
     - Adequacy (correspondence to source)
     - Cultural appropriateness (for manga context)

3. **Manual Evaluation:**
   - Side-by-side comparison of source, reference, and hypothesis
   - Rating scales for different aspects

## Troubleshooting

### "No annotation found for image"
- Check image filename format (must be like "000.jpg")
- Verify image is in the correct book's section of annotation.json

### "No translation file found"
- Run the pipeline first to generate translation.json
- Check --translation-dir path matches where translations are saved

### BLEURT checkpoint not found
- Extract the checkpoint to a directory and set `BLEURT_CHECKPOINT` to that directory.
- A `.zip` file cannot be passed directly to the evaluator.

### BLEURT scores are unexpectedly low
- Confirm translations are paired with the correct references.
- Compare systems using the same checkpoint and sample.

## Files

- `src/evaluation/bleurt_evaluator.py` - BLEURT evaluation wrapper
- `src/evaluation/evaluate_page.py` - Single-page evaluation CLI
- `src/evaluation/batch_evaluate.py` - Multi-page evaluation and statistics
- `src/evaluation/evaluate_advanced_metrics.py` - COMET-QE and M-Prometheus direct assessment
- `src/pipeline/batch_pipeline.py` - End-to-end batch processing

## Requirements

- `requirements-bleurt.txt` - Optional BLEURT dependency
- `requirements-advanced-eval.txt` - Optional COMET-QE and M-Prometheus dependencies
- Other dependencies from requirements.txt (ultralytics, PIL, manga-ocr, etc.)
