# HANDOFF: DeepECG_Docker

Mirrors the Notion page "handoff.md: DeepECG_Docker (PRs merged, Docker checks pending)" under
DeepECG Home (https://app.notion.com/p/4350855e87b681bd9358c987f04ea64c).
Repo: https://github.com/HeartWise-AI/DeepECG_Docker, branch `feat/ra-handoff-sbar` (PR #116).
Last update: 2026-12-13 11:35 EST, Robert Avram with Claude Code. **Session closed.**

## S, Situation

- Done: PRs #101 (PDF inputs), #89 (CLSA incident CVD, own Dockerfile), #102 (merge-gate skill),
  #106 (README model inventory) and #115 (this handoff, first version) are merged. `main` is at `cc6c022`.
- Merged branches deleted locally and on GitHub on 2026-12-13: `clsa-cvd-task`, `issue_100/pdf-inputs`,
  `feat/ra-readme-model-inventory`, `feat/deepecg-png-siglip2`. Each tip was the head of a merged PR
  (#89, #101, #106, #85), so nothing was lost.
- Running: nothing from this work. No tmux session, background job or GPU job. (On the dev server,
  tmux `ffr_3v`, GPU PID 1561562 and the DeepECG_STROKE Claude session belong to other work.)
- Waiting on: Jacques's review of PR #116 (this file). Nobody else is waiting on this work.
- Open issue: #78 (EfficientNetV2 thresholds missing).

## B, Background

- **Data:** no dataset was read or written. Tests use synthetic inputs and the repo fixtures.
- **Models read (not modified):**
  - CLSA CVD bundle: `/media/data1/models/DeepECG-SSL/DeepECG_SSL_WCRv2_CLSA_CVD_v1` (5 fold safetensors in `weights/`)
  - SSL encoder: `/media/data1/models/DeepECG-SSL/wcr-v2/deepecg-ssl-v2-wcr-amp-preserved-encoder.pt`
  - Hugging Face: `heartwise/DeepECG-SSL-CLSA-CVD`
- **Entry points:**
  - Main pipeline: `run_pipeline.bash` / `main.py` (settings in `heartwise.config`).
  - CLSA CVD image: `docker build -f Dockerfile.clsa-cvd`, entrypoint `python -m clsa_cvd.cli --config ... --input ... --out ...`.
  - CLSA CVD container check: `bash validate_cvd_container.bash WEIGHTS_DIR ENCODER_PT EMPTY_OUTPUT_DIR`.
  - Reproducibility: `scripts/test_ecg_reproducibility.py` and `scripts/test_png_reproducibility.py`.
    Run them on CPU, in a fresh `linux/amd64` build.
- **Environment pins that matter:**
  - The main image uses `HeartWise-AI/fairseq-signals@980e705` on Python 3.11.
  - The CVD image uses `Jwoo5/fairseq-signals@f8f0ff1` with torch 2.14 / CUDA 13.4 (NVIDIA 26.08) on Python 3.12.
    The CVD folds load only with the second stack.
  - `scipy==1.17.1`, `pypdf[crypto]==6.21.4`, `matplotlib==3.10.9`.
- **Tests on the dev server (no Docker there).** The host Python 3.12 cannot import the lab fairseq-signals fork, so use Python 3.11:

  ```bash
  uv venv -p 3.11 <venv> && VIRTUAL_ENV=<venv> uv pip install -r requirements.txt pytest
  git clone https://github.com/HeartWise-AI/fairseq-signals <fs> && cd <fs> \
    && git checkout 980e705ce957c6f46b62f0ca2cfa2d846e112bae \
    && sed -i 's/"hydra-core<1.1"/"hydra-core==1.3.2"/; s/"omegaconf<2.1"/"omegaconf==2.3.1"/' setup.py \
    && VIRTUAL_ENV=<venv> uv pip install --editable .
  ln -s <fs> fairseq-signals   # in the checkout; git-ignored
  <venv>/bin/python -m pytest -q tests/
  ```

  CLSA CVD real-weight test:
  - Use the system Python 3.12 (torch 2.14 nv26.08), without the `fairseq-signals` symlink.
  - Set `PYTHONPATH=<Jwoo5 fairseq-signals @ f8f0ff1>:.`, and set `CLSA_CVD_TEST_BUNDLE` and
    `CLSA_CVD_TEST_ENCODER` to the paths above.
  - Set `CLSA_CVD_TEST_DEVICE=cpu`, then run
    `python -m pytest tests/test_clsa_cvd.py tests/test_cvd_container_validation.py`.
- **Decisions:**
  - 2026-11-15, Robert: CLSA CVD keeps its own `Dockerfile.clsa-cvd`, an exception to "one Docker
    per modality". The main `dockerfile` does not copy `clsa_cvd/`.
  - 2026-11-15, Robert: fix and merge #101 and #89 without Jacques's review (admin bypass of the 1-approval rule).
  - 2026-12-13, Robert: delete the merged branches; #115 was squash-merged with the admin bypass.
  - 2026-12-13: from now on, session closings follow the `heartwise-session-handoff` skill.
    Under that skill, inference-repo PRs stay open for Jacques, so this PR (#116) is not merged.

## A, Assessment

| Check | Result | How |
| --- | --- | --- |
| Full suite, #101 merged with main | 412 passed, 1 skipped (ancestry reference tables absent) | Executed, host Python 3.11 |
| Full suite, #89 rebased | 433 passed, 2 skipped (ancestry tables; real-weight CVD test) | Executed, host Python 3.11 |
| CLSA CVD real weights, golden values | 22/22 passed; 5 folds strict-loaded; within 1e-6 | Executed on CPU, CVD stack |
| CVD folds in the main image stack | Strict load fails (`weight_g/weight_v` vs `parametrizations` keys) | Executed; reason for the separate image |
| README inventory vs code | Matches `models/manifest.json` and `MODEL_MAPPING` | Inspected |
| In-Docker reproducibility (#101) | Not run | No Docker on the dev server |
| `validate_cvd_container.bash` (#89) | Not run | No Docker on the dev server |

**Assumed, not checked:** the README labels "GE MUSE style" and "CardioSoft style" for the two XML layouts.

**Risks:**
- #101 and #89 went in without a human review.
- Neither has been run inside its Docker image.

## R, Recommendation

1. On a host with Docker, run the #101 reproducibility checks on CPU in a fresh `linux/amd64` build:
   `python scripts/test_ecg_reproducibility.py` and `python scripts/test_png_reproducibility.py`.
   The PNG check needs a Hugging Face key with read access to the `heartwise` org, passed with `--api-key-file`.
2. On a host with Docker and a free GPU, run
   `bash validate_cvd_container.bash <weights dir> <encoder .pt> <new empty folder>`
   with the paths in Background.
3. Ask Jacques for a post-merge review of #101 and #89, and close issue #78 (EfficientNetV2 thresholds).
4. After Jacques approves PR #116, merge it and keep this file and the Notion page in step.
