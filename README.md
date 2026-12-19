# DaLA: Zero-Shot Evaluation of Danish Grammatical Error Correction

This project compares instruction-tuned language models on **Danish grammatical error correction (GEC)** using reconstructed sentence pairs from the [DaLA dataset](https://huggingface.co/datasets/danish-foundation-models/dala). The evaluation is **zero-shot**: models are asked to correct sentences without task-specific fine-tuning or using the dataset to develop model-specific prompts.

The pipeline reconstructs the original and corrupted sentences, prepares a pooled evaluation set, generates model corrections, and evaluates the outputs quantitatively. Additional scripts create visualizations and support a smaller, blinded manual evaluation.

## 1. Project workflow

```text
DaLA dataset (pinned revision)
            |
            v
prepare_dataset.py
  - Reconstructs correct/incorrect sentence pairs
  - Creates matched control sentences and a dataset report
            |
            v
prepare_pooled_evaluation.py
  - Validates source files and metadata
  - Combines 1,664 incorrect inputs and 1,664 controls
            |
            v
AI Lab/run_gec.py (Hugging Face / PyTorch)
  - Runs one model at a time, one sentence at a time
  - Saves predictions as JSONL and run metadata as JSON
            |
            v
analysis/analyze_results.py
  - Validates model outputs and comparability
  - Computes Exact Match, control-preservation and latency metrics
            |
            +------------------------+
            |                        |
            v                        v
analysis/calculate_gleu.py   analysis/visualize_results.py
  - Standalone revised       - Generates PNG/PDF charts
    GEC-GLEU-style score       from analysis CSVs

Optional: analysis/prepare_manual_evaluation.py
  - Creates blinded Excel review forms for Munin and SnakModel
```

The source dataset's `train`, `val`, and `test` labels are retained as **provenance metadata**, not used as partitions for fitting or tuning. All reconstructed examples are pooled for inference.

## 2. Dataset and experimental design

| Component | Count |
| --- | ---: |
| Incorrect sentences requiring correction | 1,664 |
| Corresponding correct control sentences | 1,664 |
| Total evaluation inputs | **3,328** |
| Error categories | 16 |

Each erroneous sentence is paired with its original reference sentence. A control input uses that same reference sentence as its input, making it possible to examine whether a model changes text that is already correct according to the dataset.

The original DaLA split counts for the reconstructed **pairs** are 512 train, 128 validation, and 1,024 test. These labels are not used to exclude observations from the pooled experiment.

The data reconstruction assumes the row ordering and random shuffle used in the original DaLA creation code. It reverses the shuffle using seed `4242` and checks labels, corruption categories, nonempty text, and pair consistency. This is a reconstruction and structural validation procedure; it does **not** independently establish the linguistic correctness of every reference.

Pinned DaLA dataset revision:

```text
0cc96091dc265d14fb5d507114690fd85857b6da
```

## 3. Requirements and setup

The single project-root `requirements.txt` covers **DaLA dataset reconstruction, offline result analysis, visualizations, and optional Excel manual-review workbooks**. Install these dependencies from the project root:

```bash
python -m pip install -r requirements.txt
```

The file declares `pandas==3.0.5`, `datasets`, `numpy`, `matplotlib`, and `openpyxl`. The archived reconstruction report records **Python 3.13.5 and pandas 3.0.5**. The pandas version is pinned to match that report; the other dependency ranges are not a full historical environment lock. The pooled dataset preparation and core result-analysis scripts otherwise use the Python standard library. No GPU is required for these steps.

**AI Lab inference is managed separately and does not use this `requirements.txt`.** The `AI Lab/` directory contains `run_gec.py` and two Slurm/Singularity launch scripts that rely on the AI Lab's GPU container. The standard `AI Lab/run_gec.sh` documents a container-side setup with Transformers **4.49.0**. The Munin-specific `AI Lab/run_munin.sh` creates an isolated `.munin_venv` inside the AI Lab working directory and installs Transformers **4.57.6** there, without replacing the standard environment's packages. These are instructions and behavior in the launch scripts, not two additional project-root requirements files.

The archived inference metadata records **Python 3.12.9 and PyTorch 2.5.1+cu124**; the separate Transformers versions are also recorded. Reproducing model inference requires access to a compatible GPU/container and the relevant AI Lab dependencies. Installing the project-root requirements is neither necessary nor sufficient for GPU inference. Note that `run_munin.sh` defaults to a five-input smoke test (`LIMIT=5`), while `run_gec.sh` defaults to model revision `main` even though `run_gec.py` ordinarily requires a commit SHA unless `--allow-floating-revision` is supplied. See the run metadata for the resolved model commits and actual inference settings.

## 4. Step-by-step execution

Run the following commands from the project root unless another location is explicitly supplied.

### Step 1 — Reconstruct DaLA sentence pairs

```bash
python prepare_dataset.py --revision 0cc96091dc265d14fb5d507114690fd85857b6da
```

The script loads DaLA, reverses the documented shuffle, reconstructs the incorrect/reference pairs, checks their structural consistency, and produces:

| Output | Purpose |
| --- | --- |
| `data/processed/dala_gec_pairs.csv` | Incorrect sentences, reference sentences, and error categories |
| `data/processed/dala_controls.csv` | Correct, unchanged control inputs matched to the pairs |
| `data/processed/dala_evaluation_inputs.csv` | Combined preliminary evaluation inputs |
| `data/processed/dala_manual_review.csv` | Stratified sample prepared for optional review; not populated with judgments |
| `data/processed/dataset_report.json` | Dataset counts, source revision, versions, duplicate checks, and split information |

The manual-review sample is generated from the original training and validation splits and does not determine which examples enter the pooled model comparison.

### Step 2 — Prepare the pooled zero-shot evaluation set

```bash
python prepare_pooled_evaluation.py
```

This script reads **only** these upstream files:

```text
data/processed/dala_gec_pairs.csv
data/processed/dala_controls.csv
data/processed/dataset_report.json
```

It verifies dataset identity and revision, shuffle seed, split counts, category counts, pair IDs, and control/reference alignment. It then creates:

| Output | Rows / contents |
| --- | --- |
| `data/pooled/all_errors.csv` | 1,664 incorrect sentences |
| `data/pooled/all_controls.csv` | 1,664 correct controls |
| `data/pooled/evaluation_inputs.csv` | 3,328 combined inputs |
| `data/pooled/pooled_manifest.json` | Protocol information, counts, categories, provenance, and SHA-256 hashes |

The pooled preparation stage does **not** depend on `reviews/`, `review_data/`, or `data/final/`. It does not use historical review decisions to relabel or filter examples.

If an existing pooled output differs from the newly generated content, the script stops rather than overwriting it automatically. After reviewing the difference, intentional replacement is possible with:

```bash
python prepare_pooled_evaluation.py --force
```

### Step 3 — Run zero-shot inference

The inference script is `AI Lab/run_gec.py`, and the shared prompt is `AI Lab/gec_prompt.txt`. From the project root, a **validation-only** example using the archived Qwen2.5 3B model's resolved commit is:

```bash
python "AI Lab/run_gec.py" \
  --model Qwen/Qwen2.5-3B-Instruct \
  --model-revision aa8e72537993ba99e69dfaafa59ed015b17504d1 \
  --input data/pooled/evaluation_inputs.csv \
  --prompt-file "AI Lab/gec_prompt.txt" \
  --output reproduced_runs/qwen25_3b_bf16.jsonl \
  --validate-only
```

Remove `--validate-only` to run actual inference on a suitably configured CUDA GPU with the appropriate dependencies. Use separate output files for every model, preferably in a **new directory**; do not add reproduction files to the archived `analysis/outputs/` directory, because the analyzer expects one full run per model.

The same fixed prompt is passed with each input sentence in a single user message. Only the input sentence, **not the reference correction**, is supplied to the model. The script uses greedy decoding (`do_sample=False`, one beam) and evaluates a batch size of one input at a time. It also supports token limits, attention-backend selection, optional 4-bit quantization, GPU warmup, a small smoke-test limit, and a validation-only mode.

The code normally requires a **40-character model commit SHA**; the `--allow-floating-revision` flag allows a floating reference such as `main`. Importantly, the **archived full-run metadata actually records `model_revision: main` for all six models**, but each `.metadata.json` file also records the exact resolved model commit as `resolved_model_sha`. For a reproducible rerun, use the archived `resolved_model_sha` as `--model-revision`, the archived prompt and input files, and a fresh output directory. Model/software environments differed across runs; for example, Munin used Transformers 4.57.6 while several other models used 4.49.0.

Each JSONL observation records its ID, source input, reference (for later scoring), model output, status, token counts, and latency. The accompanying `.metadata.json` file records model/environment settings and version information. Existing JSONL outputs can be resumed after consistency checks; model-generation problems are recorded instead of silently discarded.

> **Timing definition:** Reported per-item latency includes tokenization, generation, and decoding, but excludes model loading and warmup. Comparisons may still be affected by hardware, quantization, attention implementation, and environment differences.

### Step 4 — Analyze model outputs

```bash
python analysis/analyze_results.py \
  --outputs analysis/outputs \
  --analysis-dir analysis \
  --inputs data/pooled/evaluation_inputs.csv
```

The script reads the archived full-run model JSONL files from `analysis/outputs/`, excludes filenames containing `smoke`, and verifies that model runs use identical input IDs, source/reference data, prompts, and dataset hashes. For a separate new set of full runs, replace `--outputs analysis/outputs` with the directory where you saved those runs. It also validates paired control examples and checks the available run metadata. A full run must contain **3,328 observations per model**; partial runs are not silently scored as complete. The archived `analysis/validation_report.json` states `canonical_inputs_verified: false`, because that existing report was created without the optional `--inputs` cross-check. The command above enables that additional check; a fresh run produced `canonical_inputs_verified: true` without errors.

Produced outputs:

| File | Purpose |
| --- | --- |
| `analysis/model_summary.csv` | Overall per-model accuracy, control preservation, non-OK statuses, and runtime summaries |
| `analysis/error_type_accuracy.csv` | Exact Match and status counts by grammatical error type |
| `analysis/all_predictions.csv` | Observation-level model predictions and metrics |
| `analysis/run_configurations.csv` | Inference settings and environment metadata |
| `analysis/validation_report.json` | Validation outcomes, warnings, and metric definitions |

### Step 5 — Calculate GEC-GLEU-style scores

```bash
python analysis/calculate_gleu.py \
  --input analysis/all_predictions.csv \
  --output-dir analysis/gleu
```

This is a **standalone revised GEC-GLEU-style implementation**, not the official GEC-GLEU scorer. It uses source, hypothesis, and reference text, whitespace tokenization, 1–4-grams, a penalty for retained source n-grams unsupported by the reference, and a BLEU-style brevity penalty.

Non-OK outputs (failed, truncated, or empty) count as empty hypotheses rather than being removed from scoring. The script compares model predictions with the unchanged-source baseline and reference-as-hypothesis oracle, and also reports category-level results.

Outputs include `analysis/gleu/gleu_model_summary.csv`, `analysis/gleu/gleu_by_error_type.csv`, and `analysis/gleu/gleu_metadata.json`. With Matplotlib installed, it also saves PNG/PDF plots unless `--no-plots` is specified.

### Step 6 — Generate comparison figures

The visualization script is `analysis/visualize_results.py`. It uses the CSVs from `analysis/analyze_results.py`:

```bash
python analysis/visualize_results.py \
  --analysis-dir analysis \
  --figures-dir analysis/figures \
  --format both
```

It produces plots of Exact Match, unchanged controls, correction quality versus control modifications, median latency, non-OK rates, performance by error type, a Munin-versus-SnakModel comparison, and the distribution of error-category sizes. If `analysis/all_predictions.csv` is present, it also creates a latency box plot. The script reads analysis CSVs without modifying them.

## 5. Evaluation metrics

| Metric | Interpretation |
| --- | --- |
| **Exact Match (EM)** | Share of erroneous inputs where a successful model output matches the DaLA reference *exactly*. Denominator: all 1,664 erroneous inputs. |
| **Unchanged controls** | Share of the 1,664 controls successfully returned exactly as received. |
| **Modified controls (all)** | All controls not successfully returned unchanged, **including non-OK outputs**. This is **not** a pure measure of harmful overcorrection. |
| **Non-OK rate** | Share of all 3,328 inputs with `possibly_truncated`, `empty_output`, or `error` status. |
| **Latency** | Mean and median per-item runtime; the analysis reports all observations and successful (`ok`) observations separately. |
| **Standalone revised GEC-GLEU** | Corpus-level n-gram-based score taking input, output, and reference into account; evaluated on erroneous sentences rather than controls. |

Exact Match is a strict string comparison: a linguistically acceptable alternative can still score as incorrect if it differs from the single dataset reference. The different measures therefore capture complementary aspects of model behavior rather than a single complete notion of linguistic quality.

## 6. Optional blinded manual evaluation

```bash
python analysis/prepare_manual_evaluation.py \
  --input analysis/all_predictions.csv \
  --output-dir manual_evaluation_recreated \
  --seed 4242
```

This supplementary procedure compares **Munin Apertus 8B** and **SnakModel 7B** using a targeted sample of **30 unique observations** (60 model outputs), with six examples drawn from each of five groups:

1. Only Munin achieves Exact Match.
2. Only SnakModel achieves Exact Match.
3. Neither model achieves Exact Match.
4. At least one model modifies a correct control input.
5. A diversified random remainder from eligible observations.

The script randomizes model A/B positions **per observation** and shuffles the final sample. It creates two Excel workbooks: a first-phase blind assessment without references and an optional second-phase assessment against the DaLA reference. It also writes a confidential model key and a sample manifest. The reported manual assessment was recorded directly in the first-phase blinded workbook; no separate reference-based scoring stage is reported. The archived files are in `analysis/manual_evaluation/`. **Do not regenerate the workbooks in that directory**, since the script writes output files that could replace the archived assessment. Keep the model key separate from evaluators when conducting a new blinded assessment.

This is **purposive, exploratory sampling**, not a population-representative random sample. It can illustrate model behavior and limitations but should not be presented as an unbiased estimate of performance across all inputs.

The separate `generate_review_files.py` utility can reconstruct historical review CSVs from `review_data/annotations_v1.json` after validation, but **this annotation file is not included in the supplied repository archive**, so the utility cannot run as-is. Those historical annotations are not part of the pooled dataset generation or the model evaluation reported here.

## 7. Reproducibility and safeguards

The code includes several checks intended to make the comparison auditable:

- Pinned DaLA source revision and reconstruction shuffle seed.
- Matched error/control pairs with consistent IDs and references.
- Input and prompt SHA-256 hashes, recorded in run metadata and checked across models.
- Resolved model commit SHAs recorded in archived run metadata, together with inference settings (e.g., token limits, precision, attention backend). The archived runs requested the floating `main` revision rather than directly pinning a commit.
- Greedy decoding and a shared prompt, with no task-specific fine-tuning.
- Strict checks against incomplete or mismatched model outputs.
- Explicit tracking of failed, empty, and potentially truncated generations.
- Output conflict checks to avoid unintended replacement of previously generated files.

The README describes reproducibility controls present in the shared scripts; actual comparability still depends on running the intended models under sufficiently consistent conditions.

## 8. Methodological limitations

1. **Reference quality:** The DaLA references have not all been independently validated. Some may be ambiguous or contain other linguistic issues. Dataset reconstruction checks structure, not linguistic validity.
2. **Exact Match strictness:** Correct alternatives may receive no Exact Match credit when they do not equal the single reference character for character.
3. **Control interpretation:** Modifying an already correct input is not automatically harmful; the reported all-controls modification measure also includes unsuccessful generations.
4. **GEC-GLEU implementation:** The included scorer is a standalone implementation, not the authors' official software; report its exact name and settings when presenting scores.
5. **Fairness of speed comparisons:** Hardware, model size, precision, attention mode, and software versions can influence timing.
6. **Blinded review scope:** The optional manual sample is small and deliberately targeted, so it should support qualitative interpretation rather than population-level conclusions.
7. **Pooled evaluation design:** Original split assignments are only provenance fields. The project evaluates zero-shot correction and does not perform a train/validation/test model-development experiment.

## 9. References and research transparency

- [DaLA dataset on Hugging Face](https://huggingface.co/datasets/danish-foundation-models/dala)
- [DaLA dataset creation code](https://github.com/N-essuno/DaLA/blob/main/dala/create_dala.py)

The fixed prompt is included at `AI Lab/gec_prompt.txt`. Archived inference metadata records the actual resolved model commits and GPU/software environment; smoke-test runs are excluded from the aggregate analysis. Report the limitations of reference-based metrics when interpreting these results.