# DeepECG_Docker

DeepECG_Docker is a repository designed for deploying deep learning models for ECG signal analysis and comparing their performance over a Bert Classifier model or a specified ground truth. The pipeline have to be run in a docker container for backward library compatibility.
This pipeline offers 3 modes of processing:
- **Preprocessing**: Preprocess the ecg signals and save them in the `preprocessing/` folder
- **Analysis**: Analyze the ecg signals and save the results in the `outputs/` folder (using the preprocessed data)
- **Full run**: Preprocess the ecg signals and analyze them, saving both the preprocessed and analyzed data in the `preprocessing/` and `outputs/` folders respectively

## Table of Contents
- [Features](#features)
- [Installation](#installation)
- [Project Structure](#project-structure)
- [Models](#models)
- [Input data formats](#input-data-formats)
- [Optimal Thresholds](#-optimal-thresholds)
- [Configuration](#configuration)
- [Usage](#usage)
- [DeepECG-Ancestry (external validation)](#-deepecg-ancestry-external-validation)
- [CLSA incident CVD](#clsa-incident-cvd-five-fold-ensemble)
- [Testing](#testing)
- [Docker](#docker)
- [DeepECG-PNG (ECG images)](#️-deepecg-png-ecg-images)
- [Output Folder Structure](#-output-folder-structure)
- [Adding Support for New XML Formats](#-adding-support-for-new-xml-formats)
- [Contributing](#contributing)
- [Citation](#citation)

## 🚀 Features

- **15 pinned inference models** in one image (9 signal, 5 image, 1 text; full list in [Models](#models)):
  - Signal models: WCR and EfficientNetV2 on 12-lead XML or NPY, each for 77 classes, LVEF <= 40%, LVEF < 50% and incident AFib at 5 years; production EchoNext on raw MUSE XML for structural heart disease
  - Image models (ECG page PNG or JPEG, or vector PDF report): DeepECG-SigLIP2 for 77 classes, SHD, LVEF <= 40%, LVEF < 50% and incident AFib at 5 years; DeepECG-DINOv3 (frozen probes on the DINOv3-SigLIP2 encoder) for the same five plus HCM and acute coronary occlusion (ACO)
  - BERT (English/French) that turns the machine diagnosis text into 77-class ground truth for metrics
- **Input type detected per file** from its extension: XML, NPY, PNG, JPEG and PDF rows can be mixed in one CSV, with no format flag (see [Input data formats](#input-data-formats))
- **Single-lead NPY input** placed into one, several or all 12 leads (`single_lead` in `heartwise.config`)
- **Holter / external-validation ingestion** (`ingestion/`, Icentia-11k adapter) that reuses the same preprocessing and models
- **DeepECG-Ancestry (DeepECG-Pop)**: the five-fold ECG ancestry score and its external-validation pipeline, in its own image (`dockerfile.ancestry`)
- **CLSA incident CVD**: five-fold DeepECG-SSL WCRv2 ensemble for incident cardiovascular disease, in its own image (`Dockerfile.clsa-cvd`)
- Every model revision pinned in `models/manifest.json`; downloads are cached per commit
- Configuration through `heartwise.config` only; CPU and GPU support

## 🛠️ Installation 

1. 📥 Clone the repository:
   ```
   git clone https://github.com/HeartWise-AI/DeepECG_Docker.git
   cd DeepECG_Docker
   ```

2. 🔑 Initialize the local credential file (Python 3):
   ```bash
   python -m utils.credentials
   ```
   This creates an ignored `api_key.json` with an empty `HUGGING_FACE_API_KEY`
   and preserves an existing file. `api_key.example.json` is the tracked template.
   Public, ungated models work with the key left empty. For private or gated
   models, obtain read access on Hugging Face and enter your token in the local
   `api_key.json`. Never commit this file. Setup and inference also create an empty
   file automatically when the configured path is missing.

3. 📄 Populate a csv file containing the data to be processed, example: inputs/data_rows_template.csv (see [Usage](#usage) for more details)
   - If using DICOMs, update the root path in [extract_metada_from_dicoms.py](utils/extract_metada_from_dicoms.py) then run the script to extract the metadata from the DICOMs
      ```
      python utils/extract_metada_from_dicoms.py
      ```

4. 🐳 Build the docker image:
   ```
   docker build -t deepecg-docker .
   ```

5. 🚀 Run the docker container: (see [Docker](#docker) for more details)
   ```
   docker run --gpus all -v $(pwd)/api_key.json:/app/api_key.json:ro -v $(pwd)/inputs:/app/inputs -v $(pwd)/outputs:/app/outputs -v $(pwd)/ecg_signals:/app/ecg_signals:ro -v $(pwd)/preprocessing:/app/preprocessing -i deepecg-docker
   ```

6. Connect to the container
   ```
   docker exec -it deepecg_docker bash
   ```

7. Run pipeline
   ```
   bash run_pipeline.bash --mode full_run --csv_file_name data_rows_template.csv
   ```

## Project Structure

```
DeepECG_Docker/
│
├── models/
│   ├── manifest.json                 # Pinned Hugging Face revisions
│   ├── bert_classifier.py
│   ├── efficientnet_wrapper.py
│   ├── heartwise_model_factory.py
│   ├── resnet_wrapper.py
│   ├── siglip2_wrapper.py            # DeepECG-SigLIP2 image models
│   ├── dinov3_bank.py                # DeepECG-DINOv3 encoder, probe heads, single-image predictor and CLI
│   ├── dinov3_wrapper.py             # DeepECG-DINOv3 task models of the CSV pipeline
│   └── wcr_ecg_transformer.py        # WCR signal models
│
├── inputs/
│   ├── data_rows_template.csv          # Mixed NPY/XML example
│   ├── data_rows_template_npy.csv      # NPY-only example
│   ├── data_rows_template_xml.csv      # XML-only example
│   └── data_rows_template_png.csv      # PNG image example
│
├── outputs/
│   ├── batch_1/                    # Preprocessing reports per batch
│   │   ├── ecg_processing_detailed_report.csv
│   │   └── ecg_processing_summary_report.csv
│   ├── {model}_{date}_{task}.json           # Metrics (JSON)
│   ├── {model}_{date}_{task}.csv            # Metrics (CSV)
│   ├── {model}_{date}_{task}_probabilities.csv  # Per-file predictions
│   └── missing_files_{date}.csv             # Files not found (if any)
│
├── preprocessing/
│   └── (preprocessed files will be saved here)
│
├── thresholds/
│   └── wcr_77_classes_ecg_machine_diagnosis.json  # WCR optimal thresholds (MHI training)
│
├── ingestion/                          # External validation on annotated datasets (no BERT)
│   ├── mapping.py, metrics.py          # Dataset-independent: label mapping, metrics
│   └── icentia11k/                     # Icentia-11k single-lead Holter (see its README)
│
├── ancestry/                           # DeepECG-Ancestry pipeline (own image, see below)
├── clsa_cvd/                           # CLSA incident CVD task (own image, see below)
│
├── utils/
│   └── ...
│
├── dockerfile                          # Main inference image
├── dockerfile.ancestry                 # DeepECG-Ancestry image
├── Dockerfile.clsa-cvd                 # CLSA incident CVD image
├── heartwise.config
├── api_key.json
├── main.py
├── README.md
├── requirements.txt
└── run_pipeline.bash
```

## Models

Every model below is pinned to an exact Hugging Face commit in [`models/manifest.json`](models/manifest.json) (the ancestry folds in [`ancestry/model_manifest.json`](ancestry/model_manifest.json)). Which models run for a task is set in `heartwise.config` with `signal_models` and `image_models`; the per-task mapping is `MODEL_MAPPING` in [`utils/constants.py`](utils/constants.py). Output files are named after the value in the "Model name" column.

### Signal models

| Architecture | Config value (`signal_models`) | Model name | Task | CSV label / file column | Weights |
| --- | --- | --- | --- | --- | --- |
| WCR | `wcr` | `wcr_77_classes` | 77 ECG findings (multilabel) | `ecg_machine_diagnosis` / `77_classes_ecg_file_name` | [`heartwise/wcr_77_classes`](https://huggingface.co/heartwise/wcr_77_classes) |
| WCR | `wcr` | `wcr_lvef_equal_under_40` | LVEF <= 40% | `lvef_40` / `lvef_40_ecg_file_name` | [`heartwise/wcr_lvef_equal_under_40`](https://huggingface.co/heartwise/wcr_lvef_equal_under_40) |
| WCR | `wcr` | `wcr_lvef_under_50` | LVEF < 50% | `lvef_50` / `lvef_50_ecg_file_name` | [`heartwise/wcr_lvef_under_50`](https://huggingface.co/heartwise/wcr_lvef_under_50) |
| WCR | `wcr` | `wcr_afib_5y` | Incident AFib at 5 years | `afib_5y` / `afib_ecg_file_name` | [`heartwise/wcr_afib_5y`](https://huggingface.co/heartwise/wcr_afib_5y) |
| EfficientNetV2 | `efficientnet` | `efficientnetv2_77_classes` | 77 ECG findings (multilabel) | `ecg_machine_diagnosis` / `77_classes_ecg_file_name` | [`heartwise/efficientnetv2_77_classes`](https://huggingface.co/heartwise/efficientnetv2_77_classes) |
| EfficientNetV2 | `efficientnet` | `efficientnetv2_lvef_equal_under_40` | LVEF <= 40% | `lvef_40` / `lvef_40_ecg_file_name` | [`heartwise/efficientnetv2_lvef_equal_under_40`](https://huggingface.co/heartwise/efficientnetv2_lvef_equal_under_40) |
| EfficientNetV2 | `efficientnet` | `efficientnetv2_lvef_under_50` | LVEF < 50% | `lvef_50` / `lvef_50_ecg_file_name` | [`heartwise/efficientnetv2_lvef_under_50`](https://huggingface.co/heartwise/efficientnetv2_lvef_under_50) |
| EfficientNetV2 | `efficientnet` | `efficientnetv2_afib_5y` | Incident AFib at 5 years | `afib_5y` / `afib_ecg_file_name` | [`heartwise/efficientnetv2_afib_5y`](https://huggingface.co/heartwise/efficientnetv2_afib_5y) |
| EchoNext (production DeepECG) | `echonext` | `echonext` | Structural heart disease (SHD), with 12 component probabilities | `shd` / `shd_ecg_file_name` | `heartwise/echonext-mhi` (private; read access required) |

WCR and EfficientNetV2 accept the ordinary 12-lead XML/NPY path and its shared preprocessing.
EchoNext is opt-in and follows the production DeepECG contract instead: it reads a raw GE MUSE XML
Rhythm waveform at 2500, 5000 or 10000 samples per recorded lead, derives the four augmented leads,
removes baseline wander and combines the waveform with age, sex, ventricular/atrial rate, PR interval,
QRS duration and corrected QT. It accepts raw MUSE XML only—NPY, CLSA XML and `single_lead` are not
supported—and requires a Hugging Face token with read access to the private repository. All seven
metadata fields are required; an invalid row is reported and skipped rather than imputed. XML paths
must resolve within `ecg_signals_path`.

The EchoNext probabilities CSV contains `ground_truth` plus the production outputs, in this order:
`lvef_lte_45`, `lvwt_gte_13`, `aortic_stenosis_moderate_severe`,
`aortic_regurgitation_moderate_severe`, `mitral_regurgitation_moderate_severe`,
`tricuspid_regurgitation_moderate_severe`, `pulmonary_regurgitation_moderate_severe`,
`rv_systolic_dysfunction_moderate_severe`, `pericardial_effusion_moderate_large`, `pasp_gte_45`,
`tr_max_gte_32` and `shd`. The Docker pipeline reports raw probabilities and computes binary metrics
against the `shd` output when labels are present; it does not apply a diagnostic threshold.

### Image models (ECG page PNG or JPEG, or PDF report)

One shared SigLIP-2 ViT-B/16 encoder ([`heartwise/SigLIP-2_BaseEncoder`](https://huggingface.co/heartwise/SigLIP-2_BaseEncoder)) with one linear probe per task. All five are selected with `image_models: deepecg_siglip2`. See [DeepECG-PNG](#️-deepecg-png-ecg-images) for preprocessing and outputs.

| Model name | Task | CSV label / file column | Weights |
| --- | --- | --- | --- |
| `deepecg_siglip2_77_classes` | 77 ECG findings (multilabel) | `ecg_machine_diagnosis` / `77_classes_ecg_file_name` | [`heartwise/SigLIP2_77_classes`](https://huggingface.co/heartwise/SigLIP2_77_classes) |
| `deepecg_siglip2_shd` | Structural heart disease (SHD) | `shd` / `shd_ecg_file_name` | [`heartwise/SigLIP2_SHD`](https://huggingface.co/heartwise/SigLIP2_SHD) |
| `deepecg_siglip2_lvef_equal_under_40` | LVEF <= 40% | `lvef_40` / `lvef_40_ecg_file_name` | [`heartwise/SigLIP2_LVEF_equal_under_40`](https://huggingface.co/heartwise/SigLIP2_LVEF_equal_under_40) |
| `deepecg_siglip2_lvef_under_50` | LVEF < 50% | `lvef_50` / `lvef_50_ecg_file_name` | [`heartwise/SigLIP2_LVEF_under_50`](https://huggingface.co/heartwise/SigLIP2_LVEF_under_50) |
| `deepecg_siglip2_afib_5y` | Incident AFib at 5 years | `afib_5y` / `afib_ecg_file_name` | [`heartwise/SigLIP2_AFIB_5Y`](https://huggingface.co/heartwise/SigLIP2_AFIB_5Y) |

SHD signal files are scored only when `signal_models` includes `echonext`; the default signal selection
remains `efficientnet,wcr`, so enabling EchoNext does not change existing deployments.

### DINOv3 image models (ECG page PNG or JPEG, or PDF report)

The DINOv3 ViT-B/16 image tower of DeepECG-PNG's DINOv3-SigLIP2 pretraining (W&B
`mhi_ai/deepecg_dinov3_siglip2` run zo59vdxk, epoch 30) with frozen linear probes, all in one pinned
repository: [`heartwise/DeepECG-PNG_DINOv3-SigLIP2_epoch030`](https://huggingface.co/heartwise/DeepECG-PNG_DINOv3-SigLIP2_epoch030)
(`base/epoch_030.pt` + `probes/<head>/`). One encoder pass per page feeds every head. Each probe comes in two
versions, chosen in `heartwise.config`:

- `image_models: deepecg_dinov3`: probes fitted on clean rendered pages (`<task>_clean`). Use for native
  digital ECG pages (exports, PDFs, renders).
- `image_models: deepecg_dinov3_aug`: probes fitted on a 25/25/25/25 mix of clean, photographed,
  multi-layout and both (`<task>_aug`). Use for photographs and other layouts.

The output file names carry the choice (`deepecg_dinov3_...` or `deepecg_dinov3_aug_...`).

| Model name (clean / aug) | Prediction | Task / CSV columns | Probe folder | Test AUROC (clean) |
|---|---|---|---|---|
| `deepecg_dinov3[_aug]_77_classes` | 77 ECG findings (multilabel, probabilities only) | `ecg_machine_diagnosis` / `77_classes_ecg_file_name` | `ecg77_*` | 0.97 (macro) |
| `deepecg_dinov3[_aug]_shd` | Structural heart disease (EchoNext definition) | `shd` / `shd_ecg_file_name` | `shd_*` | 0.77 |
| `deepecg_dinov3[_aug]_lvef_equal_under_40` | LVEF <= 40% | `lvef_40` / `lvef_40_ecg_file_name` | `lvef_le40_*` | 0.89 |
| `deepecg_dinov3[_aug]_lvef_under_50` | LVEF < 50% | `lvef_50` / `lvef_50_ecg_file_name` | `lvef_lt50_*` | 0.87 |
| `deepecg_dinov3[_aug]_afib_5y` | Incident AFib at 5 years | `afib_5y` / `afib_ecg_file_name` | `afib_5y_*` | 0.68 |
| `deepecg_dinov3[_aug]_hcm` | Confirmed HCM vs rest | `hcm` / `hcm_ecg_file_name` | `hcm_*` | 0.71 |
| `deepecg_dinov3[_aug]_aco` | Acute coronary occlusion | `aco` / `aco_ecg_file_name` | `aco_*` | 0.87 |

Off by default (decision of 2026-11-26), loadable only on request through the single-image predictor
(`heads=` / `--heads`): `hcm_3class` (rest / probable / confirmed HCM, softmax, probabilities only, test
macro AUROC 0.64) and `acco_vs_aico` (complete vs incomplete occlusion, test AUROC 0.61, only meaningful for
ECGs with an occlusion; the predictor marks it not applicable when `aco` is negative). No amyloidosis head
exists for this encoder.

Each head is `z = (feature - mean) / scale`, `sigmoid(z @ weight.T + bias)` (softmax for `hcm_3class`),
float32, on the encoder's 1536-d concat[CLS, mean patch tokens] computed under bfloat16 autocast as at probe
fitting. Thresholds are validation Youden points from each head's `thresholds.json`; the 77 classes and
HCM 3-class have none. The loader refuses a head whose `head.json` names another encoder file or SHA-256.
The architecture is built locally (the gated `facebook/dinov3-vitb16-pretrain-lvd1689m` is never
contacted); `base/epoch_030.pt` loads strictly under any transformers block layout. Pages get the SigLIP2
preprocessing at 448x896, plus EXIF orientation and white compositing of transparent pages (both no-ops for
opaque, upright pages). Research use only: no calibration analysis, no external validation, single centre
(MHI).

**Licence.** The encoder weights derive from Meta's DINOv3 ViT-B/16 and are distributed under the
[DINOv3 License](https://ai.meta.com/resources/models-and-libraries/dinov3-license/); anyone running or
redistributing these models (including images built with `RUN_MODELS_SETUP=true`) must accept its terms.

**Relation to the PACS-AI container.** PACS-AI (`model-examples/DeepECG-CLIP-DINOv3` in
HeartWise-AI/pacs-ai-backend, v1.1.0) serves the fine-tuned ACO and ACCO-vs-AICO models plus six clean
probes from `heartwise/deepecg_clip_dinov3_acs` @ `badd718`, not this bank. The `aco` row above is the frozen
probe (test AUROC 0.87), not the fine-tuned model (0.92). A later PACS-AI change may switch to this bank while
keeping the fine-tuned heads.

**HCM 3-class.** This loader supports softmax heads (`classifier.activation: softmax`, no cutoffs). The
PACS-AI head format is sigmoid only, so `hcm_3class` cannot be served there until that format gains softmax
support; here it stays off by default.

**Parity check** (`scripts/dinov3_probe_parity.py`): compares every head of a probe folder with the saved
scores of its fit (feature to score, tolerance 2e-5) and runs a few test pages end to end. `--probes-dir`
selects the folder under `--snapshot`; by default it uses `probes_all18` when present (the NAS copy, where
`probes/` holds only the six heads PACS-AI serves) and `probes` otherwise. The loader takes the same choice as
`_DeepECG_DINOv3_Bank(folder, device, probes_dir=...)`; the served path always reads `probes/`.

**Single image, outside the CSV pipeline** (`models/dinov3_bank.py`, which needs only torch, transformers, safetensors and `utils/`):

```python
from models.dinov3_bank import DeepECG_DINOv3_Predictor
predictor = DeepECG_DINOv3_Predictor(variant="clean", device="cuda:0", hugging_face_api_key=key)
# or snapshot_folder="/path/to/local/copy" (base/ and probes/), no download
result = predictor.predict_image("page.png")   # path (PNG / JPEG / PDF) or PIL image
# {"variant": "clean", "encoder_sha256": "...", "heads": [
#   {"id": "shd", "label": "SHD (...)", "probability": 0.38, "threshold": 0.537, "positive": false, "applicable": true},
#   {"id": "ecg77:Afib", "label": "Afib", "probability": 0.01, "threshold": null, "positive": null, "applicable": true}, ...]}
```

```bash
python -m models.dinov3_bank --image page1.png page2.pdf --variant clean --device cuda:0 \
    --snapshot /path/to/local/copy        # or --api-key-file api_key.json
# one JSON line per image; --heads aco shd ... selects heads (hcm_3class, acco_vs_aico only when named)
```

`threshold` is null for probability-only outputs, `positive` is null when there is no threshold or the head
is not applicable. Single-output heads use the probe task as `id`; the 77 classes use `ecg77:<label>`.

### Text model (ground truth for the 77 classes)

| Model name | Role | Weights |
| --- | --- | --- |
| `Bert_diagnosis2classification_En_Fr` | Converts the `ecg_machine_diagnosis` text (English or French) into 77 labels, used as ground truth for the 77-class metrics. Runs for the 77-class task on rows that have diagnosis text; its probabilities are written next to the model probabilities as `<finding>_bert_model` columns. | [`heartwise/Bert_diagnosis2classification_En_Fr`](https://huggingface.co/heartwise/Bert_diagnosis2classification_En_Fr) |

`models/manifest.json` also pins the earlier English-only [`heartwise/Bert_diagnosis2classification`](https://huggingface.co/heartwise/Bert_diagnosis2classification); the pipeline does not select it.

### Models outside the main pipeline

| Model | Input | Where it runs | Weights |
| --- | --- | --- | --- |
| DeepECG-Ancestry (DeepECG-Pop), five-fold ensemble on the WCR SSL backbone | 12-lead NPY, plus genotypes and ancestry calls for validation | `dockerfile.ancestry` and the `ancestry` CLI, not `main.py` (see [DeepECG-Ancestry](#-deepecg-ancestry-external-validation)) | `heartwise/DeepECG-SSL_Ancestry` (access-gated; manifest revision is still `PENDING-UPLOAD`) |
| CLSA incident CVD: five-fold DeepECG-SSL WCRv2 ensemble. Outputs `p_ecg` (calibrated ECG model), `risk_Aplus` (with hypertension) and `risk_ecg_age_sex` (MHI variant) | 12-lead NPY (`clsa` 500 Hz CardioSoft ADC, `muse` 250 Hz or `mv250` 250 Hz in mV), plus `age`, `female` and optional `hypertension`, in CSV or Parquet | `Dockerfile.clsa-cvd` (`python -m clsa_cvd.cli`), not the main image (see [CLSA incident CVD](#clsa-incident-cvd-five-fold-ensemble)) | [`heartwise/DeepECG-SSL-CLSA-CVD`](https://huggingface.co/heartwise/DeepECG-SSL-CLSA-CVD); NAS `/media/data1/models/DeepECG-SSL/DeepECG_SSL_WCRv2_CLSA_CVD_v1`; encoder `deepecg-ssl-v2-wcr-amp-preserved-encoder.pt` |

## Input data formats

Each file listed in a `<task>_ecg_file_name` column is routed by its extension, so one CSV can mix all
formats below. Paths are relative to `ecg_signals_path` (`/app/ecg_signals` in Docker) or absolute.

| Format | Extension | Goes to | What is accepted | Template |
| --- | --- | --- | --- | --- |
| XML, MHI layout | `.xml` | Signal models | `Waveform.LeadData` blocks with a `LeadID` per lead (GE MUSE style export). EchoNext additionally requires a `Rhythm` waveform, recorded leads I, II and V1-V6, supported sample counts, demographics and resting ECG measurements. | [data_rows_template_xml.csv](inputs/data_rows_template_xml.csv) |
| XML, CLSA layout | `.xml` | Signal models | `RestingECGMeasurements` with `LeadOrder` and per-lead `StripData.WaveformData` (CardioSoft style) | [data_rows_template_xml.csv](inputs/data_rows_template_xml.csv) |
| NumPy array | `.npy` | Signal models | 12 leads, `(samples, 12)` or `(12, samples)`, at least 2500 samples; longer signals are downsampled by an integer step to 2500 (10 s at 250 Hz). Arrays with NaN are refused. With `single_lead` set, one lead of shape `(2500,)`, `(2500, 1)` or `(1, 2500)` ([Single-lead input](#single-lead-input)) | [data_rows_template_npy.csv](inputs/data_rows_template_npy.csv) |
| ECG page image | `.png`, `.jpg`, `.jpeg` | Image models | A rendered 12-lead page; a real non-animated PNG or single-picture JPEG, at most 50 megapixels ([DeepECG-PNG](#️-deepecg-png-ecg-images)) | [data_rows_template_png.csv](inputs/data_rows_template_png.csv) |
| ECG PDF report | `.pdf` | Image models | A vector (not scanned) PDF with one ECG page in the 3x4 + lead II rhythm layout, at most 20 MB and 20 pages. The leads are read from the drawing, redrawn as a training-style page in memory and scored like a PNG; refused PDFs are listed in `unreadable_images_<ts>.csv` ([PDF reports](#️-deepecg-png-ecg-images)) | same columns as images |

Any other XML layout is reported as `Unknown XML format` in the preprocessing report and skipped; see
[Adding Support for New XML Formats](#-adding-support-for-new-xml-formats). DICOM
waveforms and scanned ECGs (images of paper or scanned PDFs) are not read.

Columns of the input CSV, per task:

| Task | Label column | File column | Label values | Signal models | Image models |
| --- | --- | --- | --- | --- | --- |
| 77 findings | `ecg_machine_diagnosis` (report text, scored by BERT) | `77_classes_ecg_file_name` | free text | yes | yes |
| LVEF <= 40% | `lvef_40` | `lvef_40_ecg_file_name` | 0/1 | yes | yes |
| LVEF < 50% | `lvef_50` | `lvef_50_ecg_file_name` | 0/1 | yes | yes |
| Incident AFib at 5 years | `afib_5y` | `afib_ecg_file_name` | 0/1 | yes | yes |
| Structural heart disease | `shd` | `shd_ecg_file_name` | 0/1 | no | yes |

Labels are needed only for metrics; rows without labels still get predictions. Signal files are
preprocessed to `(2500, 12)` arrays, saved as `.base64` files in `preprocessing_folder`, so two signal
files may not share a basename. Images are decoded in memory and nothing derived from them is written.

## 📊 Optimal Thresholds

Optimal classification thresholds are stored in `utils/constants.py` and in JSON files under `thresholds/`. During inference, these thresholds are used to binarize model predictions and log diagnostic warnings.

### Threshold Status by Model

| Model | Task | Thresholds | Source | Location |
|-------|------|------------|--------|----------|
| BERT Classifier | 77 classes | Available (77 labels) | Manual tuning | `utils/constants.py` → `BERT_THRESHOLDS` |
| WCR | 77 classes | Available (76 labels, Brugada N/A) | MHI training data (Youden index) | `utils/constants.py` → `WCR_THRESHOLDS`, `thresholds/wcr_77_classes_ecg_machine_diagnosis.json` |
| EfficientNetV2 | 77 classes | **Missing** | — | — |
| WCR | LVEF <= 40% | Available | MHI training data | [thresholds/digital_biomarker_final.json](https://github.com/HeartWise-AI/DeepECG_Docker/blob/main/thresholds/digital_biomarker_final.json) |
| WCR | LVEF < 50% | Available | MHI training data | [thresholds/digital_biomarker_final.json](https://github.com/HeartWise-AI/DeepECG_Docker/blob/main/thresholds/digital_biomarker_final.json) |
| WCR | AFIB 5Y | Available | MHI training data | [thresholds/digital_biomarker_final.json](https://github.com/HeartWise-AI/DeepECG_Docker/blob/main/thresholds/digital_biomarker_final.json) |
| WCR | LQTS | Available | MHI training data | [thresholds/digital_biomarker_final.json](https://github.com/HeartWise-AI/DeepECG_Docker/blob/main/thresholds/digital_biomarker_final.json) |
| WCR | LQTS TYPE | Available | MHI training data | [thresholds/digital_biomarker_final.json](https://github.com/HeartWise-AI/DeepECG_Docker/blob/main/thresholds/digital_biomarker_final.json) |
| EfficientNetV2 | LVEF <= 40% | **Missing** | — | — |
| EfficientNetV2 | LVEF < 50% | **Missing** | — | — |
| EfficientNetV2 | AFIB 5Y | **Missing** | — | — |
| EfficientNetV2 | LQTS | **Missing** | — | — |
| EfficientNetV2 | LQTS TYPE | **Missing** | — | — |
| DeepECG-SigLIP2 | 77 classes | None by design (probabilities only) | | |
| DeepECG-SigLIP2 | SHD, LVEF <= 40%, LVEF < 50%, AFIB 5Y | Available | Validation set (Youden index) | `thresholds.json` in each pinned Hugging Face snapshot |
| DeepECG-DINOv3 | 77 classes, HCM 3-class | None by design (probabilities only; reference values in `thresholds.json` `reference_thresholds`) | | |
| DeepECG-DINOv3 | SHD, LVEF <= 40%, LVEF < 50%, AFIB 5Y, HCM, ACO | Available | Validation set (Youden index) | `probes/<head>/thresholds.json` in the pinned snapshot |

### Notes
- **WCR 77-class thresholds** were computed on the MHI training set using the Youden index (maximizing sensitivity + specificity - 1). The full JSON includes per-label AUC, AUPRC, F1, threshold, and prevalence metrics.
- **Brugada** has no threshold (no positive samples in training data).
- During WCR 77-class inference, the pipeline logs the number of predictions exceeding each label's threshold for monitoring purposes.
- Binary models (LVEF, AFIB 5Y) compute thresholds dynamically at evaluation time using the Youden index when ground truth is available.

## 📄 Usage

You can run XML inputs alone, NPY inputs alone, or both formats together in one
CSV and one pipeline run. Choose the corresponding template:

| Input formats | Template |
| --- | --- |
| NPY and XML together | [data_rows_template.csv](inputs/data_rows_template.csv) — first row NPY, second row XML |
| NPY only | [data_rows_template_npy.csv](inputs/data_rows_template_npy.csv) |
| XML only | [data_rows_template_xml.csv](inputs/data_rows_template_xml.csv) |

The combined template contains the exact rows from the NPY-only and XML-only
templates, preserving their filenames, diagnosis text, and outcome labels.

The pipeline chooses each file's decoder from its extension; no format flag is
needed. XML and NPY signals are processed together, with one combined probabilities
CSV and metrics JSON/CSV per selected model and task.

1. Prepare your input data:
   - Copy the appropriate template and use each row with its matching ECG file, diagnosis text, and outcome labels. When substituting another ECG, update those values together.
   - The supplied rows use `dummy_ecg.npy` and `dummy_ecg.xml`. These share a filename stem, so the current pipeline rejects running them together: both would map to `dummy_ecg.base64`. To run this example as a mixed cohort, give the files distinct stems and update their corresponding CSV filenames, keeping each file's diagnosis and labels unchanged.
   - For each task, add two columns with the following format:
     ```
     'ecg_machine_diagnosis': '77_classes_ecg_file_name',
     'afib_5y': 'afib_ecg_file_name',
     'lvef_40': 'lvef_40_ecg_file_name',
     'lvef_50': 'lvef_50_ecg_file_name',
     'shd': 'shd_ecg_file_name'          # images, or raw MUSE XML with EchoNext enabled
     ```
   - A file column may list **signals** (`.xml`, `.npy`), **ECG page images** (`.png`, `.jpg`, `.jpeg`) or **ECG PDF reports** (`.pdf`), mixed
     in the same CSV: the input type of each file is detected from its extension (there is no flag), and each
     task runs the models selected in `heartwise.config` for that input type (see [DeepECG-PNG](#️-deepecg-png-ecg-images)).
   - `ecg_machine_diagnosis` (string): Diagnosis from the ECG machine
   - `77_classes_ecg_file_name` (string): The ECG signal **file names** machine ecg diagnosis
   - `afib_5y` (int): Binary classification of incident AFIB at 5 years
   - `afib_ecg_file_name` (string): The ECG signal **file names** incident AFIB at 5 years
   - `lvef_40` (int): Binary classification of LVEF <= 40%
   - `lvef_40_ecg_file_name` (string): The ECG signal **file names** LVEF <= 40%
   - `lvef_50` (int): Binary classification of LVEF < 50%
   - `lvef_50_ecg_file_name` (string): The ECG signal **file names** LVEF < 50%
   - Place your input CSV file in the `inputs/` directory
   - Select your CSV with `--csv_file_name`, for example: `bash run_pipeline.bash --mode full_run --csv_file_name data_rows_template.csv`. Use `data_rows_template_npy.csv` or `data_rows_template_xml.csv` to run either format alone.

2. Pipeline configuration:
   - When using docker, you only need to change the actual csv filename. Edit the [heartwise.config](heartwise.config) file to set the desired configuration:

     - `diagnosis_classifier_device`: Specifies the device to be used for the diagnosis classifier model. Example: `cuda:0` for using the first GPU.
     - `signal_processing_device`: Specifies the device to be used for the signal processing model. Example: `cuda:0` for using the first GPU.
     - `batch_size`: Defines the batch size for processing the data. Example: `32`.
     - `output_folder`: The directory where the output files will be saved. Example: `/app/outputs`.
     - `hugging_face_api_key_path`: The path to the file containing the HuggingFace API key. Example: `/app/api_key.json`.
     - `signal_models`: Models run on signal files, comma-separated, among `efficientnet`, `wcr` and `echonext`. EchoNext applies only to the SHD task and accepts production-format MUSE XML only. Example: `efficientnet,wcr,echonext`.
     - `image_models`: Models run on ECG page images (`.png`, `.jpg`, `.jpeg`) and ECG PDF reports (`.pdf`), among `deepecg_siglip2`, `deepecg_dinov3` (clean probes) and `deepecg_dinov3_aug` (augmented probes). Example: `deepecg_siglip2` or `deepecg_dinov3`.
     - `data_path`: The path to the input CSV file containing the data. Example: `/app/inputs/data_rows_template.csv`.
     - `mode`: The mode of the pipeline (overwriten by docker command line). Example: `analysis` | `preprocessing` | `full_run`.
     - `ecg_signals_path`: The path to the ecg signals files parsed in docker command line. Example: `/app/ecg_signals`.
     - `preprocessing_folder`: The path to the folder where the preprocessed files will be saved. Example: `/app/preprocessing`.
     - `preprocessing_n_workers`: The number of workers to be used for the preprocessing. Example: `16`.
     - `single_lead`: `none` (default) for 12-lead input; `all`, a lead name or a comma-separated list of lead names for single-lead NPY files (see [Single-lead input](#single-lead-input)).

3. Notes:
   - **Single ECG processing**: When running the pipeline with only one ECG file, metrics computation (AUC, F1, etc.) is automatically skipped since these metrics require multiple samples. Predictions are still generated and saved normally.

### Single-lead input

An NPY file can hold one lead instead of twelve: shape `(2500,)`, `(2500, 1)` or `(1, 2500)` (10 s at 250 Hz;
longer signals are downsampled as for 12-lead files). Set `single_lead` in `heartwise.config`:

| `single_lead` | 12-lead input given to the models |
| --- | --- |
| `none` (default) | The file must have 12 leads; a single-lead file fails. |
| `all` | The lead is copied into all 12 leads. |
| `I`, `II`, ..., `V6` | The lead goes into that lead only; the other 11 are zero. |
| A list, for example `V1,V2,V3,V4,V5,V6` | The lead is copied into the listed leads; the others are zero. Each lead once, separated by commas. |

Single-lead signals then go through the same legacy preprocessing and models as 12-lead ECGs and give the same
output files (77 probabilities per ECG). The PTB-XL power scaling and line-noise cleaning use the lead that has the signal (lead I for 12-lead
input). XML files are always read as 12-lead. With a lead name or a list, every file of the run is scaled and
cleaned on that lead (the first of a list), 12-lead files included, so run 12-lead and single-lead files
separately.

EchoNext cannot be combined with `single_lead`; the pipeline rejects that configuration before inference.

A lead copied into several leads, or left at zero, is not a 12-lead tracing: the models were trained on real
12-lead ECGs, so treat single-lead results as a separate use that needs its own validation.

Long annotated recordings (Holter) are scored with a dataset adapter in [`ingestion/`](ingestion/), which
cuts them into 10 s windows and uses the same 12-lead input, preprocessing and models in memory. See
[ingestion/icentia11k/README.md](ingestion/icentia11k/README.md).

## 🧬 DeepECG-Ancestry (external validation)

A separate pipeline in `ancestry/`, packaged by `dockerfile.ancestry` with the same Python,
PyTorch and pinned `fairseq-signals` commit as the default image. It takes a partner site's ECGs,
genotypes and ancestry calls and
returns **one privacy-audited zip of aggregate tables**: the locus-level genetic replication of the
ECG ancestry score, the nine ECG-trait polygenic scores, the 77-finding fairness audit on true
versus ECG-inferred ancestry, and the eight pre-specified external-validation analyses. Nothing
per-patient leaves the site, and the run itself needs no network.

The imported ancestry implementation is based on
[`984b7f7`](https://github.com/HeartWise-AI/DeepECG_Docker_Ancestry/commit/984b7f7bc733a1626b628a7684062da5bec86337),
the force-pushed `DeepECG-Ancestry` branch head used for this integration.

It is configured by `ancestry.config` in the same flat format as `heartwise.config`, and driven by
`run_ancestry.bash` the way `run_pipeline.bash` drives `main.py`. Every step below is one command
of the same shape:

```bash
bash run_ancestry.bash --mode <mode> [extra arguments ...]
python -m ancestry <mode> --help          # the same thing without the wrapper, and its options
```

### The run, step by step

Steps 1–4 are what every site does, in this order. Step 5 is whichever study the site signed up
for; step 6 is the only thing that travels back.

| # | step | command | what it gives you |
|---|---|---|---|
| 1 | **Build the image** (or `docker load` a shipped tarball) | `docker build -f dockerfile.ancestry -t deepecg-ancestry:1.0.0 .` | the build fails if the package does not import or a mode cannot parse its arguments, and both plink binaries are checked against `licenses/plink.SHA256SUMS.txt` |
| 2 | **Account for the weights** | `bash run_ancestry.bash --mode weights` | prints where each artefact will come from — Hugging Face at a pinned revision, or a local path — and touches the network for nothing. `--download` fetches them, `--verify DIR` checks a copy you already have |
| 3 | **Survey the data — read-only** | `bash run_ancestry.bash --mode survey` | opens a sample of every file you intend to pass and reports units, genome build, columns, people per ancestry stratum and whether there is ground truth. It writes nothing, and it is the cheapest place to find a format problem. **Send this output back before going further** |
| 4 | **Selftest** | `bash run_ancestry.bash --mode selftest` | a whole synthetic cohort end to end, with the privacy assertions. Must print `ALL CHECKS PASSED` with **0 skipped** — a skip means the weights or the plink binaries are not where the image expects them |
| 5a | **The genetics study** | `bash run_ancestry.bash --mode all` | `prepare → score → traits → geno → loci → pgs → fairness → figures → package`, in order. Add `--with-scan` for the genome-wide scan, `--ses FILE` for the deprivation arms |
| 5b | **External validation** | `bash run_ancestry.bash --mode prepare`<br>`bash run_ancestry.bash --mode validate` | the eight pre-specified analyses from a single inference pass. `validate` is deliberately **not** inside `all`: it scores `all_genotyped/` itself, so chaining it would score every ECG twice. Both routes share the same `prepare` output |
| 6 | **Send back exactly one file** | `bash run_ancestry.bash --mode package` | one privacy-audited zip of `results/`, re-audited file by file as it is written. Already included at the end of `all` |

### Every stage, in one table

[`docs/ANCESTRY.md`](docs/ANCESTRY.md) carries the canonical table: one row per mode with what it
does, what it needs, what it writes, whether its output travels back, and how long it takes on a
~25,000-ECG cohort. Every flag of every mode also carries its own `--help` text, which at an
air-gapped site is the documentation; a test asserts there is no undocumented flag.

Before handing the image to anyone, `python tests/release_audit.py <selftest-out-dir>` prints 67
checks over a completed run: the command surface, the privacy properties of what comes back, that
every promised analysis produced its file, the flags a site needs to fit this to their data, the
documentation, and that the separate image remains aligned with the default DeepECG runtime
without copying or changing the default pipeline.

### Re-running a single stage

Each stage of `all` is also its own mode, so a stage that fails can be re-run on its own without
repeating the ones before it. `work/` holds everything a later stage needs.

| mode | what it does |
|---|---|
| `convert` | VCF/BCF → plink2 pgen, once. Optional but strongly recommended for VCF sites: everything else reads a VCF directly, perhaps a hundred times over |
| `prepare` | RFMix + the ECG inventory → the roster, the ancestry strata, model-ready arrays |
| `score` | DeepECG-Pop and the 77-finding head over every ECG, once each |
| `traits` | NeuroKit2 ECG measurements off the site's own waveforms. Run it **even if the site has a cart panel** — see below |
| `geno` | one variant subset, within-stratum PCs, kinship, plink-format phenotype files |
| `loci` | the discovery leads, per stratum. **The headline genetic result** |
| `pgs` | the trait-PGS positive control, the decile curves, and the ancestry-score PGS |
| `scan` | optional and expensive: the genome-wide scan and its Manhattan, per stratum |
| `fairness` | the 77-finding audit, on genetic ancestry and on ancestry inferred from the ECG |
| `ses` | optional: is the signal explained by area-level socioeconomic deprivation? |
| `metrics`, `admixed`, `ensemble` | the stand-alone pieces `validate` already covers |
| `figures` | every plate, drawn from the tables above, computing nothing |
| `submit` | optional: write (and with `--go`, submit) the whole graph as Slurm job arrays. Slurm is never required — `all` does the same work on one machine |

### ECG measurements: two rulers, and the one `pgs` believes

The trait-PGS positive control (`pgs`) needs the site's own ECG measurements, and there are two
ways to get them: the **cart's precomputed panel**, passed with `--measurements FILE`, and
**NeuroKit2** run here on the same waveforms by mode `traits`. They are different instruments —
they agree well on heart rate, QRS and QT and much less well on PR and on the wave amplitudes
(the per-measurement agreement we observed ships as `ref/neurokit_vs_device.csv`) — so which
one you use
changes the control, and only one of the two disagreeing can be an instrument problem.

**Run both on the first pass.** That is the default, and it is the only setting that can tell a
broken score from a disagreeing ruler: a trait that clears t = 3 on one ruler and not the other is
a measurement disagreement, while a trait that fails on *both* is a genotyping, liftover or
allele-matching failure and invalidates that trait's downstream numbers.

```bash
# recommended first pass: both rulers, one control row each, printed side by side
bash run_ancestry.bash --mode traits                                 # writes work/measurements.csv
bash run_ancestry.bash --mode pgs --measurements /data/cart_panel.csv

# then, if you want one ruler only
... --mode pgs --measurements /data/cart_panel.csv --measurement-source device
... --mode pgs --measurement-source neurokit
```

| flag | what it does |
|---|---|
| `--measurement-source both` | *(default)* one control row per ruler per trait, plus a side-by-side table of the two and a verdict on each disagreement |
| `--measurement-source device` | the cart panel only. **A trait the panel does not carry is filled from NeuroKit**, with `source` reading `neurokit (fill)` and the reason in `note` — nothing is silently dropped |
| `--measurement-source neurokit` | NeuroKit only, with the cart panel as the same per-trait fill |
| `--measurement-map FILE.json` | for a panel that spells its columns differently, or to pin one trait to one instrument |

The map applies to **your** panel only (the NeuroKit table always carries this image's own column
names), and it refuses an unknown trait by name rather than ignoring it. The nine traits are `HR`,
`PR`, `QRS`, `QT`, `JT`, `QRSamp`, `Tamp`, `QRSTangleF`, `QRSTangle`; the last has no local
measurement anywhere and says so instead of being matched to the nearest thing.

```json
{ "HR":   "VENT_RATE",
  "Tamp": { "column": "T_AMPLITUDE_V6", "source": "device" },
  "QT":   { "source": "neurokit" } }
```

The flags that matter at scale, and the modes that take them: `--device` and `--batch-size` on
the scoring modes (`score`, `validate`, `metrics`, `admixed`, `ensemble`); `--threads` on the
genetic modes (`convert`, `geno`, `loci`, `pgs`, `scan`); `--shard` on `score` and `traits` and
`--jobs` on `traits`, to split the work; `--reuse-prepared` on `prepare`, to point a run at
arrays prepared earlier instead of rebuilding them; and `--from-mode`, `--skip` and
`--keep-going` on `all`, to resume a long run rather than restart it.

### Where the weights come from

The fold weights live in the access-gated `heartwise/DeepECG-SSL_Ancestry` repository, fetched by
pinned revision like every other model here. The frozen discovery tables travel in that same
snapshot under `reference/` rather than in this repository, because they are aggregates of UK
Biobank, MHI and CLSA participants and this repository is public; `ancestry/reference/README.md`
says how to point a run at them. The shared SSL backbone needs no upload at all — it is
`base_ssl.pt` in the already-pinned public `wcr_77_classes` snapshot, verified byte-identical to
the backbone the folds were fine-tuned from. Set `weights_source` in `ancestry.config` to
`huggingface`, `local` or `auto`, and `ancestry_model_repo` / `ancestry_model_revision` to point
at a different snapshot.

The ancestry model snapshot is named in `ancestry/model_manifest.json`, but the ancestry task is not
registered in the regular `main.py` pipeline. This keeps the default image and its input/output
contract unchanged; ancestry inference and validation run only through `dockerfile.ancestry` and
the `ancestry` CLI.

### Ancestry image regression on the approved NPY cohort

Compare a candidate image with the deployed Ancestry image on the 25 approved anonymized NPYs
stored on the NAS:

```bash
python scripts/test_ancestry_npy_reproducibility.py \
  --baseline-image deepecg-ancestry:latest \
  --candidate-image deepecg-ancestry:feat-ancestry-docker \
  --models-root /path/to/approved/ancestry-models \
  --work-dir /path/to/new/private/ancestry-comparison
```

The default inputs are `/mnt/data1/datasets/unit_tests/ECGs/npy`; pass the approved local or NAS
fold bundle with `--models-root`. The source NPYs contain raw ADC counts, so this check
applies the documented `0.00488` ADC-to-millivolt factor in memory and records it in both output
files. The NAS inputs are mounted read-only and never modified. Both images run without network
access; the report compares the five fold probabilities and their ensemble mean for every ECG.
The default absolute tolerance is `1e-6`, which covers floating-point roundoff across the legacy
PyTorch 2.4/CUDA 12.1 and current PyTorch 2.8/CUDA 12.8 runtimes; pass `--atol 0` when a bitwise
comparison is required. The report always records the selected tolerance, maximum difference and
number of values outside tolerance.
The per-ECG artifacts remain in the private work directory and must not be committed. This is a
software regression check, not a clinical or ancestry-performance analysis.

**Start here: [`docs/ANCESTRY.md`](docs/ANCESTRY.md).** Then
[`docs/ANCESTRY_USER_GUIDE.md`](docs/ANCESTRY_USER_GUIDE.md) for a site running it,
[`docs/ANCESTRY_QUESTIONS.md`](docs/ANCESTRY_QUESTIONS.md) for what each output is for and what a
single site cannot answer, [`inputs/README_ancestry_inputs.md`](inputs/README_ancestry_inputs.md)
for the three input files, and [`docs/ANCESTRY_DEPLOY.md`](docs/ANCESTRY_DEPLOY.md) for shipping
the image to a site that cannot build it.

## CLSA incident CVD (five-fold ensemble)

This dedicated task preserves ECG amplitude and accepts baseline ECG NPY files
plus `age` (years), `female` (0/1), and optional `hypertension` (0/1).
`npy_path` is required. Outcome labels and a Hugging Face token are not required
when the approved artifacts are mounted locally. CSV and Parquet are supported.

The task runs in its own image, `Dockerfile.clsa-cvd` (see below), not in the main
`dockerfile`: its folds load only with the upstream `Jwoo5/fairseq-signals` commit and
PyTorch 2.14 pinned there. The main image's fairseq-signals fork refuses them at strict load.

```bash
docker build -f Dockerfile.clsa-cvd -t deepecg-clsa-cvd .
docker run --rm --gpus all \
  -v /approved/models:/models:ro -v $(pwd)/inputs:/app/inputs:ro -v $(pwd)/outputs:/app/outputs \
  deepecg-clsa-cvd --config /app/clsa_cvd.example.json \
  --input /app/inputs/clsa_ecgs.parquet --out /app/outputs/clsa_cvd.parquet
```

From a checkout with that environment, `python main.py --task clsa_cvd ...` with the same
arguments routes to the same code.

Set the config paths to the five final CLSA fold safetensors and matching WCRv2
encoder. Paths are relative to the config file unless absolute. Choose `format`
explicitly: `clsa` means 500-Hz CardioSoft ADC (multiply by 0.005 mV, polyphase
resample); `muse` means 250-Hz MUSE ADC (multiply by 0.00488 mV); `mv250` means
already-scaled millivolts at 250 Hz. The lead order must be I, II, III, aVR, aVL,
aVF, V1–V6. This task bypasses the legacy batch spectral scaling and filtering.

Outputs are `p_ecg` (calibrated Model A), `risk_Aplus` (when hypertension is
provided), and `risk_ecg_age_sex` (the unrecalibrated MHI variant). The external
variant uses the mean of *uncalibrated* fold probabilities; it is not Model A+.
Rows with invalid/missing inputs retain their position and receive `ecg_ok=false`
and an error; the command exits 2 if any row fails. Model loading/inference errors
are fatal. Age checks accept 18–100 years; CLSA development ages were 45–85.

Default `precision: "float32"` disables TF32 for reproducible single/batch
inference. Historical saved predictions were computed with CUDA bfloat16,
batch size 128. To reproduce them, set `precision: "bfloat16"` and
`batch_size: 128`. These arithmetic modes differ slightly: in the protected
3,906-ECG audit, IEEE float32 differed from historical calibrated ECG scores by
up to 0.001780 and A+ by 0.000998. Historical bfloat16 mode matched within
0.000000085. Do not claim identical outputs across precision modes. The
full-precision logistic coefficients reproduce saved A+ equation outputs within
2.3e-16 when supplied the stored ECG probabilities.

The validated local environment used PyTorch NVIDIA 26.08 (CUDA 13.4) and
fairseq-signals commit `f8f0ff1c788a82c2059cb452cd5462898867489e`.
Container execution is still pending; the legacy Docker dependency stack has
not been certified for this task. Mount model artifacts read-only. API keys are
no longer copied into the image; existing tasks that need a key must mount their
key file at runtime. No CVD weights, patient data or credentials are committed.

Tests: `PYTHONPATH=. python -m pytest -q tests/`. Protected parity and benchmark
scripts are maintained in the CLSA review workspace, with aggregate reports.

The protected suite passed all 18 tests with local artifacts. The real-weight
synthetic regression is skipped unless `CLSA_CVD_TEST_BUNDLE` and
`CLSA_CVD_TEST_ENCODER` are set; it never downloads weights. The shareable
synthetic generator and expected outputs are in `tests/fixtures/clsa_cvd_synthetic.json`.

### Candidate CVD container build

`Dockerfile.clsa-cvd` is a separate candidate that uses the validated NVIDIA
26.08 Python/PyTorch/CUDA family and pins the actual Jwoo5 fairseq-signals commit.
`requirements-clsa.txt` pins the observed direct runtime versions; their wheel
metadata resolves successfully. This is not a completed container-build result.
The image asserts Python 3.12, PyTorch 2.14 and CUDA 13.4 before accepting a build.

On an approved Docker/GPU executor:

```bash
bash validate_cvd_container.bash \
  /approved/models/DeepECG_SSL_WCRv2_CLSA_CVD_v1/weights \
  /approved/models/wcr-v2/deepecg-ssl-v2-wcr-amp-preserved-encoder.pt \
  /approved/output/clsa_container_validation
```

The runner checks the explicit local daemon, builds the image, records its immutable
ID and base-image metadata, mounts all model inputs read-only, verifies all seven
artifact hashes, and exercises synthetic single/batch inference. Proxy CA trust
is mounted at build time via `CODEX_PROXY_CERT` when configured. The runner does
not start/reconfigure a daemon, read API keys or publish the image. Once this
passes, repeat the protected cohort parity check in the built image before
claiming deployment validation. The present executor lacks Docker, its daemon
socket, CAP_SYS_ADMIN and unprivileged user namespaces, so it cannot run this gate.

Verified outside Docker (2026-11-15): with the host's PyTorch 2.14.0 (NVIDIA 26.08 build),
Python 3.12 and `Jwoo5/fairseq-signals@f8f0ff1`, the real-weight regression
(`tests/test_clsa_cvd.py::test_protected_synthetic_model_golden`) passes on CPU against the
NAS bundle `DeepECG_SSL_WCRv2_CLSA_CVD_v1`: five folds strictly loaded, outputs equal to the
golden values within 1e-6. The built-image run above is still pending.

For the legacy Dockerfile's optional `RUN_MODELS_SETUP=true` build, supply its
key JSON with BuildKit, for example `--secret id=hf_api_key,src=/approved/key.json`.
The temporary mount is available only to the setup step and is not copied into
an image layer. The default setup-disabled build and the CVD candidate do not
require that key. This build path still requires validation on a Docker executor.

## Testing

Run the complete pipeline once, including BERT and all eight signal models, on
50 approved de-identified ECGs (25 XML and 25 equivalent decoded NPY files) and
compare with saved reference predictions:

```bash
python scripts/test_ecg_reproducibility.py \
  --ecg-dir /mnt/data1/datasets/unit_tests/ECGs \
  --input-csv "$PWD/tests/fixtures/reproducibility/data_rows_reproducibility_50.csv" \
  --reference "$PWD/tests/fixtures/reproducibility/data_rows_reproducibility_50.torch211-cpu.reference.json" \
  --api-key-file "$PWD/api_key.json" \
  --work-dir /path/to/new/private/test-results \
  --gpu 0
```

The default ECG root is `/mnt/data1/datasets/unit_tests/ECGs`, with XML fixtures
under `xml/` and NPY fixtures under `npy/`; use `--ecg-dir` to override the root
on another machine. The CSV keeps basename-only references and selects exactly
25 XMLs and 25 NPYs; extra files under either folder are not included. The NPYs
contain the same decoded signals as their original XMLs, before shared scaling
and cleaning.

The work directory must be new. Omit `--gpu` to use CPU. The test builds once with
`--pull --no-cache` from a source-only context, downloads BERT and the eight
signal models at the reference's Hugging Face commit revisions, verifies their
file hashes, then runs the actual `main.py --mode full_run` pipeline once with
network disabled. The run starts with empty preprocessing and output folders;
the source ECG directory and downloaded model weights are mounted read-only.
No ECG data or API keys are copied into the image.

The test requires every ECG in every model output, finite probabilities in
`[0, 1]`, successful preprocessing reports, identical preprocessed signal hashes,
and identical raw BERT and signal-model probabilities. It rejects missing or duplicate rows and missing
model outputs. `--atol` explicitly permits an absolute probability tolerance;
the default is zero. A nonzero exit means the test did not pass. The input CSV
and ECG hashes must match the reference. Environment differences (package versions,
fairseq commit, Python, CUDA, and GPU model) are reported separately.

The fixed reference is `tests/fixtures/reproducibility/data_rows_reproducibility_50.torch211-cpu.reference.json`
(the default for `--reference`), recorded on CPU with the torch 2.11 image on 2026-12-13. The earlier
`data_rows_reproducibility_50.reference.json` (torch 2.8, GPU) is kept for comparison; the image no longer
matches it at tolerance zero (EfficientNetV2 differs by up to 1.2e-4, WCR is identical on GPU). It contains raw predictions for all 50 ECGs:
BERT's 77 probabilities, both signal models' 77 probabilities, and six binary
model probabilities per ECG. It was saved from the validated full pipeline run.
The test never regenerates or overwrites it. The reference and input CSV live in
`tests/fixtures/reproducibility/`; actual ECG files remain outside git. Replacing
the reference requires reviewing and accepting new expected results.

Artifacts include `report.json`, input/source hashes in `provenance.json`, model
revisions and file hashes in `models.json`, package versions, the fairseq commit,
image metadata, a copy of the reference, and logs and outputs under `run/`.
`run/outputs/` contains the model CSVs; `report.json` contains overall pass/fail,
the maximum absolute difference and count of differing values for each model,
and preprocessing/environment comparisons. Keep the entire
private work directory to preserve the evidence and downloaded snapshots.
The test checks a fresh build against the saved results. Package
versions and upstream Git repositories in the general Docker build are still
floating; this is not yet a guarantee of identical results across future rebuilds
or different hardware.

The input CSV follows `inputs/data_rows_template.csv`: diagnosis text,
binary outcome labels, and the four corresponding filename columns. Each row
must use the same ECG for every task. The prepared 50-record CSV contains XML
diagnosis text and synthetic binary labels obtained by thresholding the saved
WCR probabilities at 0.5. These labels are test inputs, not observed clinical
outcomes. The pipeline calculates metrics as usual; metrics against synthetic
labels must not be interpreted as clinical performance. The regression check
compares raw probabilities, not metrics or thresholded predictions. Preprocessing
scales signals using the whole cohort, so keep the same ECG selection when
comparing results.

Synthetic regression checks (run inside the image with `tests/` and `scripts/`
mounted under `/app`) cover strict output validation, XML worker isolation, and
evaluation mode. Credential and download tests use synthetic snapshots:

```bash
python -m unittest discover -s tests -p test_reproducibility.py -v
python -m pytest tests/test_png_reproducibility.py -q
python tests/test_error_collector.py
python -m unittest discover -s tests -p test_model_downloads.py -v
```

### PNG reproducibility test

The PNG pipeline has the same pinned, offline regression workflow for the 25
approved ECG pages under `/mnt/data1/datasets/unit_tests/ECGs/png`:

```bash
python scripts/test_png_reproducibility.py \
  --png-dir /mnt/data1/datasets/unit_tests/ECGs/png \
  --input-csv "$PWD/tests/fixtures/reproducibility/data_rows_png_reproducibility_25.csv" \
  --reference "$PWD/tests/fixtures/reproducibility/data_rows_png_reproducibility_25.torch211-cpu.reference.json" \
  --api-key-file "$PWD/api_key.json" \
  --work-dir /path/to/new/private/png-test-results
```

The test performs a clean source-only Docker build, verifies the pinned BERT,
base encoder, and five classifier snapshots and their file hashes, then disables
networking for inference. It passes no PNG mode or image-model flag: the normal
extension routing (`.png`, `.jpg`, `.jpeg` and `.pdf` rows go to the image models) and
`heartwise.config` select SigLIP2. It requires all
five prediction files, checks every probability is finite and in `[0, 1]`, and
fails if a PNG was missing, unreadable, or sent through signal preprocessing.
The default tolerance is zero. The checked-in reference contains file hashes,
model hashes, environment metadata, and raw probabilities only; ECG pages remain
outside git.

## 🐳 Docker

The image contains an empty `api_key.json`. Public models can run without a
credential mount. To use a token, initialize the host file as described above,
then mount it read-only as shown below. Actual credentials are excluded from the
build context and must never be copied into the image.

Optional preloading downloads the pinned model files during the build. Without a key:

```bash
docker build --build-arg RUN_MODELS_SETUP=true -t deepecg-docker .
```

To preload models requiring access, pass the local key as a temporary BuildKit secret:

```bash
docker build --build-arg RUN_MODELS_SETUP=true \
  --secret id=hf_api_key,src=api_key.json -t deepecg-docker .
```

Preloading prints each model's availability and a summary. Denied access,
unavailable revisions, and download failures are reported without blocking the
image build. It downloads files without instantiating the models. Runtime inference
loads only models selected by the CSV tasks and the model settings. An unavailable
unselected model does not block inference; a selected model that cannot be downloaded
or loaded produces an error and a nonzero exit status.

### Pinned models and cached downloads

`models/manifest.json` records each registered model's Hugging Face repository
and exact 40-character commit SHA. Docker preloading and runtime downloads use
this same manifest. The nine reproducibility models retain the revisions in the
saved reference; the legacy BERT model has its own pinned revision.

Snapshots are stored under `weights/<model>/<owner>--<repository>/<commit>/`.
Before publishing a completion marker, setup fetches the pinned repository file
list and verifies that every file is present with the expected size. An offline
fallback to a partial download cannot become a complete cache. Cache hits check
that all recorded files exist with the expected sizes; the reproducibility test
additionally verifies their SHA-256 hashes against the reference. Concurrent
downloads are locked, interrupted downloads can be retried, and changing a
revision uses a separate directory. Old unversioned `weights/<model>/` files are
left untouched and are not trusted or reused automatically. Mount `/app/weights`
to a persistent host directory if downloads should survive container removal.

An empty key explicitly uses anonymous access. If access fails, the message
explains whether to supply credentials/check permissions, verify a revision,
or check connectivity/cache permissions. Hugging Face may hide private repositories
as unavailable, so an anonymous failure does not prove that a repository is missing.

To update a model, obtain its exact Hugging Face commit SHA, change its entry in
`models/manifest.json`, and review the resulting predictions. The reproducibility
test rejects a manifest revision that differs from its reference. For an intentional
model update, separately review and approve new reference files and expected
probabilities; the test never overwrites the reference automatically. A model
revision change does not pin Python packages, CUDA, or other image dependencies.

### Interactive shell (recommended for Cursor / IDE terminals)

If `docker run -it ...` hangs or shows a blank screen in Cursor’s terminal, start the container in the background and attach a shell with `docker exec -it`. The image keeps the container running by default.

**1. Start the container (no `-it`):**
```bash
docker run -d --gpus all --name deepecg \
  -v $(pwd)/api_key.json:/app/api_key.json:ro \
  -v $(pwd)/inputs:/app/inputs \
  -v $(pwd)/outputs:/app/outputs \
  -v $(pwd)/ecg_signals:/app/ecg_signals:ro \
  -v $(pwd)/preprocessing:/app/preprocessing \
  deepecg-docker
```

**2. Open an interactive shell:**
```bash
docker exec -it deepecg bash
```

You’ll get a prompt inside the container. Run the pipeline manually when you’re ready, e.g.:
```bash
./run_pipeline.bash --mode full_run --csv_file_name data_rows_template.csv
```

When you’re done, exit the shell (`exit`) and stop the container: `docker stop deepecg`. Remove it before the next run if you reuse the name: `docker rm deepecg` (or use `docker rm -f deepecg` to remove a running container).

## 🖼️ DeepECG-PNG (ECG images)

DeepECG-PNG reads ECG **page images (PNG)** instead of signals: a SigLIP-2 ViT-B/16 image encoder
(run ux5uajqm) with linear probes for **77 classes, SHD, LVEF ≤ 40 %, LVEF < 50 % and incident AFib
at 5 years**. Images are preprocessed exactly as in training (grayscale, stretched to 224×224,
CLIP normalization); it expects ECG pages rendered like the training images.

**1. Weights (Hugging Face).** The SigLIP2 models use the same pinned manifest download path as the
signal models. `models/manifest.json` identifies one shared base encoder
([`heartwise/SigLIP-2_BaseEncoder`](https://huggingface.co/heartwise/SigLIP-2_BaseEncoder)) and five
independent classifier repositories: 77 classes, SHD, LVEF ≤ 40%, LVEF < 50%, and incident AFib at
5 years. Each immutable snapshot is stored under `weights/<manifest-key>/<repository>/<commit>/`,
either by `models_setup.py` or on first use. The encoder is loaded once per process/device; each task
loads its own `classifier.safetensors`, metadata, and thresholds from its pinned repository.

**2. Input CSV.** The same per-task CSV as for signals, with image file names in the file columns
(template: [inputs/data_rows_template_png.csv](inputs/data_rows_template_png.csv)). Signals and images
can be mixed in one CSV; images are never sent to the signal preprocessing.

| column | content |
|---|---|
| `<task>_ecg_file_name` (e.g. `shd_ecg_file_name`) | image file name (relative to `ecg_signals_path`) or absolute path (with Docker: a path inside the container) |
| `shd`, `lvef_40`, `lvef_50`, `afib_5y` | 0/1 labels, optional for images (metrics are computed on labelled rows) |
| `ecg_machine_diagnosis` | report text, optional for images: 77-class ground truth through the BERT classifier |

Image rows without labels get predictions only. Labels may be 0/1, `true`/`false` or `yes`/`no`; any
other value is treated as missing (with a warning). Images that are missing or cannot be decoded are
skipped and listed (`missing_files_<ts>.csv`, `unreadable_images_<ts>.csv`); the other images still run.
The image probes use the image only (no age or sex input).

Each image is opened with its own format's decoder only, after a header check: a `.png` must be a real,
non-animated PNG and a `.jpg` / `.jpeg` a real single-picture JPEG (no MPO), both at most 50 megapixels
(ECG pages are ~1–3). Anything else, e.g. a TIFF renamed `.png`, is refused and listed as unreadable, so
no other Pillow decoder is ever reached. The model was trained on PNG renders: on JPEG copies of the same validation pages (quality 75–95)
the binary-task probabilities moved by 0.002 on average (at most 0.019), and 1–3 of 192 calls flipped.

**PDF reports.** A `.pdf` row goes to the same image models, with no flag. Its ECG is read from the
PDF's vector drawing (pypdf): the 12 leads, in mV, from the printed grid, speed, gain, calibration pulses
and lead labels, which must agree with each other and with the Einthoven / Goldberger lead relations.
The leads are then redrawn as a training page (1250×625, the training renderer) and preprocessed
exactly like a PNG. On a PDF and the PNG of its page, the model inputs are identical.
- **Accepted:** a vector (not scanned) PDF with the standard 3×4 layout plus a 10 s lead II rhythm strip,
  one gain and readable lead labels. Owner-password-only PDFs (print/copy restrictions, RC4 or AES) open.
- **Multi-page PDFs:** exactly one page may look like an ECG (a red millimetre grid or a trace), and it must
  have both; pages with neither (e.g. a text report) are ignored. With 0 or 2+ such pages the PDF is refused:
  a page is never chosen among several. A trace here is any stroked dark line of 20+ points, so a report page
  with a drawn signature, chart or outlined logo also makes the PDF ambiguous (filled logos, images and text
  do not).
- **Refused, and listed in `unreadable_images_<ts>.csv` with the reason:** anything else. That includes
  password-protected, malformed or scanned PDFs, other layouts, and these limits: more than 20 MB, more than
  20 pages, more than 20 MB of decoded drawing content, more than 2,000,000 drawing operators and operands
  (1,000,000 in any one content stream), more than 100,000 text operations / 2 MB of text, or a font map
  over 1 MB. A form drawn several times counts each time. Also refused, although the ECG may be fine:
  traces split into pieces of fewer than 20 points.

  The other rows still run, and the log gives counts only (no paths). A PDF refused for one task is not read
  again for the next unless the file changed on disk; it stays listed with its first reason.
- **Memory:** each PDF is extracted in memory when the model reads its row, never before and never to disk
  (no PNG, Base64 or embedding file). The image DataLoader then runs in the main process (`num_workers` 0),
  so one PDF is held at a time. On CPU, extracting one PDF takes ~2–3 s, and it is done again for each task
  that lists it.

**3. Run.** `image_models: deepecg_siglip2` is the default in `heartwise.config`; no other setting is needed:
```bash
docker run -d --gpus all --name deepecg \
  -v $(pwd)/api_key.json:/app/api_key.json:ro \
  -v $(pwd)/inputs:/app/inputs \
  -v $(pwd)/outputs:/app/outputs \
  -v /path/to/pngs:/app/ecg_signals:ro \
  -v $(pwd)/preprocessing:/app/preprocessing \
  deepecg-docker
docker exec -it deepecg ./run_pipeline.bash --mode full_run --csv_file_name my_pngs.csv
```

**4. Outputs** (in `output_folder`), as for the other models: per task,
`<model>_<ts>_<task>_probabilities.csv` (e.g. `deepecg_siglip2_lvef_equal_under_40_<ts>_lvef_40_probabilities.csv`,
with the same columns as the signal models) and the metrics `<model>_<ts>_<task>.json` / `.csv` (empty
when the task has no labels). The 77-class classifier returns all 77 probabilities.
The validation Youden thresholds of the binary probes are in the snapshot's `thresholds.json`.

With a GPU (`signal_processing_device: cuda:0`) the encoder runs once per minibatch and all five
tasks reuse those features. Images are decoded only as their minibatch is read and no derived image
or Base64 file is persisted. The in-process feature cache is capped at 500,000 rows (about 1.43 GiB
for 768-dimensional float32 embeddings); older minibatches are evicted and recomputed if a larger
cohort is processed. Split very large CSVs to retain the five-head reuse without reaching that cap.

## 📂 Output Folder Structure

After running the pipeline, the `outputs/` folder contains the following files:

### Mixed XML and NPY inputs

A task's file column can contain both XML and NPY paths, including uppercase
extensions. Each file is decoded with its own loader. Within each batch of up to
10,000 unique signal files, successful records are restored to their input order
before shared scaling and cleaning. The batch size and cohort-dependent scaling
are unchanged: changing the cohort or batch boundaries can change predictions.

XML and NPY predictions are combined per model/task: one `*_probabilities.csv`,
one metrics JSON, and one metrics CSV. Metrics cover the combined successfully
analysed records. Failed files are reported, excluded from inference in `full_run`
(even if old preprocessed files exist), and cause a nonzero exit status.

Only `.xml` and `.npy` are accepted by signal preprocessing. Sources must have
unique filename stems because preprocessed files retain the existing `<stem>.base64`
naming. For example, `record.xml` and `record.npy` must be renamed to distinct
stems; the pipeline rejects this collision before preprocessing rather than
overwriting one signal.

### Preprocessing Reports (per batch)

Located in `outputs/batch_X/` where X is the batch number:

For batches containing both formats, reports are stored separately under
`outputs/batch_X/xml/` and `outputs/batch_X/npy/`. Homogeneous batches retain the
existing location. NPY reports have no `xml_type` column.

**`ecg_processing_detailed_report.csv`** - Per-file processing status:

| Column | Description |
|--------|-------------|
| `file_id` | ECG file identifier (without extension) |
| `xml_type` | Detected XML format (e.g., `CLSA`, `MHI`) |
| `status` | `Success` or `Failed` |
| `message` | Error message if failed, empty if successful |

**`ecg_processing_summary_report.csv`** - Aggregate statistics:

| Metric | Value |
|--------|-------|
| Total Files | Number of files processed |
| Successful Files | Number of files successfully processed |
| Failed Files | Number of files that failed |
| XML Type: {type} | Count per XML format detected |

### Model Predictions and Metrics

Generated in the root `outputs/` folder with naming pattern `{model}_{datetime}_{task}`:

| File Pattern | Description |
|--------------|-------------|
| `{model}_{datetime}_{task}.json` | Performance metrics in JSON format |
| `{model}_{datetime}_{task}.csv` | Same metrics in CSV format |
| `{model}_{datetime}_{task}_probabilities.csv` | Per-file prediction probabilities |
| `missing_files_{datetime}.csv` | List of ECG files not found on disk |

**Example filenames** (format: `{model}_{YYYYMMDD_HHMMSS}_{task}`):
- `efficientnetv2_77_classes_20260206_143052_ecg_machine_diagnosis.json`
- `efficientnetv2_77_classes_20260206_143052_ecg_machine_diagnosis_probabilities.csv`
- `wcr_afib_5y_20260206_143052_afib_5y.json`

### Probabilities CSV Columns

For **77-class models** (`ecg_machine_diagnosis`), the CSV contains 155 columns:

| Column Pattern | Count | Description |
|----------------|-------|-------------|
| `file_name` | 1 | ECG file identifier |
| `{pattern}_bert_model` | 77 | BERT classifier probability for each ECG pattern |
| `{pattern}_sig_model` | 77 | Signal model (EfficientNet/WCR) probability for each pattern |

Example patterns: `Sinusal`, `Afib`, `Left bundle branch block`, `Left ventricular hypertrophy`, etc.

For **binary models** (`afib_5y`, `lvef_40`, `lvef_50`):

| Column | Description |
|--------|-------------|
| `file_name` | ECG file identifier |
| `ground_truth` | Label from input CSV (0 or 1) |
| `predictions` | Model prediction probability (0.0 to 1.0) |

### Metrics JSON Structure

The JSON contains metrics grouped by **diagnostic category** and **individual patterns**:

**Category-level metrics** (e.g., "Rhythm Disorders", "Conduction Disorder"):

```json
{
  "Rhythm Disorders": {
    "macro_auc": 0.967,
    "macro_auprc": 0.670,
    "macro_f1": 0.431,
    "micro_auc": 0.997,
    "micro_auprc": 0.991,
    "micro_f1": 0.984,
    "threshold": 0.156,
    "prevalence_gt %": 16.07,
    "prevalence_pred %": 16.96
  }
}
```

**Individual pattern metrics** (e.g., "Sinusal", "Afib", "Left bundle branch block"):

```json
{
  "Sinusal": {
    "auc": 0.936,
    "auprc": 0.996,
    "threshold": 0.994,
    "f1": 0.952,
    "prevalence_gt %": 96.28,
    "prevalence_pred %": 88.38
  }
}
```

| Metric | Description |
|--------|-------------|
| `auc` / `macro_auc` / `micro_auc` | Area Under ROC Curve |
| `auprc` / `macro_auprc` / `micro_auprc` | Area Under Precision-Recall Curve |
| `f1` / `macro_f1` / `micro_f1` | F1 Score |
| `threshold` | Optimal classification threshold |
| `prevalence_gt %` | Ground truth prevalence percentage |
| `prevalence_pred %` | Predicted prevalence percentage |

## 🔧 Adding Support for New XML Formats

ECG machines from different vendors export XML files with varying structures. The pipeline currently supports:

- **CLSA** (Canadian Longitudinal Study on Aging format)
- **MHI** (Montreal Heart Institute format)

To add support for a new XML format, modify the `XMLProcessor` class in `utils/files_handler.py`:

### Step 1: Identify the XML Structure

First, examine your XML file to understand its structure. Use the built-in helper to flatten the XML:

```python
from utils.files_handler import XMLProcessor

processor = XMLProcessor()
data_dict = processor.xml_to_dict('path/to/your/ecg.xml')

# Print all keys to understand the structure
for key in sorted(data_dict.keys()):
    print(f"{key}: {data_dict[key][:50] if isinstance(data_dict[key], str) else data_dict[key]}")
```

### Step 2: Add Detection Logic

In the `process_single_file` method (~line 322), add a condition to detect your XML format:

```python
def process_single_file(self, file_path: str):
    # ... existing code ...
    
    if 'RestingECGMeasurements.MeasurementTable.LeadOrder' in data_dict:
        xml_type = 'CLSA'
        self._process_clsa_xml(data_dict, file_id)
    elif any(f'Waveform.1.LeadData.{j}.LeadID' in data_dict for j in range(12)):
        xml_type = 'MHI'
        self._process_mhi_xml(data_dict, file_id)
    # Add your format here:
    elif 'YourVendor.UniqueKey' in data_dict:
        xml_type = 'YOUR_VENDOR'
        self._process_your_vendor_xml(data_dict, file_id)
    else:
        xml_type = 'Unknown'
        return (file_id, xml_type, 'Failed', 'Unknown XML format'), None, None
```

### Step 3: Implement the Processing Method

Add a new method to extract the 12-lead ECG data. The output must be a numpy array with shape `(samples, 12)` where samples is typically 2500 (10 seconds at 250Hz):

```python
def _process_your_vendor_xml(self, data_dict: dict, file_id: str) -> None:
    """Process YOUR_VENDOR XML format."""
    try:
        # Standard 12-lead order
        correct_lead_order = ['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']
        leads = {lead: None for lead in correct_lead_order}
        
        # Extract lead data from your XML structure
        # Adapt these keys to match your XML format
        for i in range(12):
            lead_id_key = f'YourVendor.Lead.{i}.ID'
            lead_data_key = f'YourVendor.Lead.{i}.WaveformData'
            
            if lead_id_key in data_dict and lead_data_key in data_dict:
                lead_name = data_dict[lead_id_key]
                # Decode waveform data (base64, comma-separated, etc.)
                waveform_str = data_dict[lead_data_key]
                leads[lead_name] = np.array([float(x) for x in waveform_str.split(',')])
        
        # Handle missing leads
        non_empty_lead_dim = next((leads[l].shape[0] for l in leads if leads[l] is not None), 2500)
        for lead in leads:
            if leads[lead] is None:
                logger.warning("YOUR_VENDOR file %s: lead %s missing, filling with NaN", file_id, lead)
                leads[lead] = np.full(non_empty_lead_dim, np.nan)
        
        # Stack leads into array (samples, 12)
        self.full_leads_array = np.vstack([leads[lead] for lead in correct_lead_order])
        
    except Exception as e:
        raise ValueError(f"Error processing YOUR_VENDOR XML for file {file_id}: {str(e)}") from e
```

### Key Requirements

| Requirement | Description |
|-------------|-------------|
| Lead order | Must be: I, II, III, aVR, aVL, aVF, V1, V2, V3, V4, V5, V6 |
| Output shape | `(samples, 12)` - will be transposed/resampled automatically if needed |
| Sample rate | Pipeline resamples to 2500 samples (10s at 250Hz) |
| Data type | Numeric values (float/int), decoded from base64 or text as needed |

### Common XML Vendors

Different ECG machine manufacturers use different XML schemas:

| Vendor | Common Format | Notes |
|--------|---------------|-------|
| GE Healthcare | MUSE XML | Often uses base64-encoded waveforms |
| Philips | Philips XML | May have different lead naming |
| Mortara | Mortara XML | Check for ELI format |
| Schiller | SEMA XML | European standard format |

## 🤝 Contributing

Contributions to DeepECG_Docker repository are welcome! Please follow these steps to contribute:

1. Fork the repository
2. Create a new branch for your feature or bug fix
3. Make your changes and commit them with clear, descriptive messages
4. Push your changes to your fork
5. Submit a pull request to the main repository

## 📚 Citation

If you find this repository useful, please cite our work:

```
@article{NolinLapalme2026,
  author = {Nolin-Lapalme, Alexis and Sowa, Achille and Delfrate, Jacques and Tastet, Olivier and Corbin, Denis and Kulbay, Merve and Ozdemir, Derman and No{\"e}l, Marie-Jeanne and Marois-Blanchet, Fran{\c{c}}ois-Christophe and Harvey, Fran{\c{c}}ois and Sharma, Surbhi and Ansari, Minhaj and Chiu, I Min and D'souza, Valentina and Friedman, Sam F. and Chass{\'e}, Micha{\"e}l and Potter, Brian J. and Afilalo, Jonathan and Elias, Pierre Adil and Jabbour, Gilbert and Bahani, Mourad and Dub{\'e}, Marie-Pierre and Boyle, Patrick M. and Chatterjee, Neal A. and Barrios, Joshua and Tison, Geoffrey H. and Ouyang, David and Maddah, Mahnaz and Khurshid, Shaan and Cadrin-Tourigny, Julia and Tadros, Rafik and Hussin, Julie and Avram, Robert},
  title = {Foundation models for electrocardiogram interpretation: clinical implications},
  journal = {European Heart Journal},
  year = {2026},
  pages = {ehaf1119},
  doi = {10.1093/eurheartj/ehaf1119},
  URL = {https://doi.org/10.1093/eurheartj/ehaf1119},
  note = {Online ahead of print}
}

```
