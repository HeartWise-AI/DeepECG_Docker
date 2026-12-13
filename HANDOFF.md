# HANDOFF: DeepECG_Docker

Mirrors the Notion page "handoff.md: DeepECG_Docker (Docker checks done, PACS-AI plan)" under
DeepECG Home (https://app.notion.com/p/4350855e87b681bd9358c987f04ea64c).
Repo: https://github.com/HeartWise-AI/DeepECG_Docker, on `main` (PR #116 squash-merged as `d73d57d`; this correction in PR #120).
Last update: 2026-12-13 14:10 EST, Robert Avram with Claude Code. **Session closed.**

## S, Situation

- Done: PRs #101 (PDF inputs), #89 (CLSA incident CVD, own Dockerfile), #102 (merge-gate skill),
  #106 (README model inventory), #115 (first handoff), #116 (this handoff) and #117 (ECG reproducibility worker fix
  and Docker check results) are merged.
- 2026-12-13: the Docker checks for #101 and #89 were run on sgbmavram01 (Docker, RTX 3090 and A5000,
  driver 570 / CUDA 12.8). Results in Assessment; artifacts in `~/deepecg-docker-build-runs/` there.
- Merged branches deleted locally and on GitHub on 2026-12-13: `clsa-cvd-task`, `issue_100/pdf-inputs`,
  `feat/ra-readme-model-inventory`, `feat/deepecg-png-siglip2`. Each tip was the head of a merged PR
  (#89, #101, #106, #85), so nothing was lost.
- Running: nothing from this work. No tmux session, background job or GPU job. (On the dev server,
  tmux `ffr_3v`, GPU PID 1561562 and the DeepECG_STROKE Claude session belong to other work.)
- Waiting on: Jacques's post-merge review of #116, #117, #118 and #119.
- Merged on Robert's instruction (2026-12-13, admin squash without review): #118 as `036669c`, #119 as `a479130`.
- PACS-AI deployment plan approved by Robert on 2026-12-13 (Recommendation 5); steps 1 to 3 done: draft
  pacs-ai-backend #780 (DeepECG-SSL model, tolerance-0 parity with DeepECG_Docker on one ECG), Jacques to review.
- Open issue: #78 (EfficientNetV2 thresholds missing).

## B, Background

- **Data:** no dataset was read or written. Tests use synthetic inputs and the repo fixtures.
- **Models read (not modified):**
  - On sgbmavram01 these folders are under `/mnt/data1/models`, not `/media/data1/models`.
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
    Under that skill, inference-repo PRs stay open for Jacques unless Robert explicitly asks to merge.
  - 2026-12-13 17:13 EST, Robert: force-merge #116 (admin squash without review) as `d73d57d`.
  - 2026-12-13: #117 (test-script fix plus results) was squash-merged with the admin bypass before that rule
    was noticed in this page; it needs Jacques's post-merge review.

## A, Assessment

| Check | Result | How |
| --- | --- | --- |
| Full suite, #101 merged with main | 412 passed, 1 skipped (ancestry reference tables absent) | Executed, host Python 3.11 |
| Full suite, #89 rebased | 433 passed, 2 skipped (ancestry tables; real-weight CVD test) | Executed, host Python 3.11 |
| CLSA CVD real weights, golden values | 22/22 passed; 5 folds strict-loaded; within 1e-6 | Executed on CPU, CVD stack |
| CVD folds in the main image stack | Strict load fails (`weight_g/weight_v` vs `parametrizations` keys) | Executed; reason for the separate image |
| README inventory vs code | Matches `models/manifest.json` and `MODEL_MAPPING` | Inspected |
| `docker build` of `dockerfile` at `cc6c022` | Pass, 3.5 min | Executed, sgbmavram01 |
| Repo tests inside the main image | 467 passed, 4 skipped, 14 subtests passed | Executed in the image |
| `test_ecg_reproducibility.py`, 50 ECGs, fresh `--no-cache` build | Failed on main before any model ran ("Configured models do not match the reference": #113 added `echonext`); fixed in #117. GPU: preprocessing identical, WCR 4/4 bit-exact, BERT max 7.5e-7, EfficientNetV2 max 1.2e-4; passes at `--atol 2e-4`, not 0. CPU: EfficientNetV2 max 8.3e-4 (reference recorded on GPU) | Executed |
| `test_png_reproducibility.py`, 25 pages | Max diff 2.6e-6 on CPU (reference is CPU), 3.5e-6 on GPU; not 0 | Executed |
| `validate_cvd_container.bash` (#89) | Image builds and passes its in-image asserts. GPU run cannot start: NGC 26.08 needs CUDA 13.4, host driver is 12.8. Same image on CPU: model execution verified, artifact hashes match, max error 1.2e-7, single vs batch 0 | Executed |

Why not tolerance 0: both references predate `c4ec1c7` (2026-11-27: torch 2.8 to 2.11, transformers 5.10;
`environment_identical: false`). The model code is main's.

**Host gotchas (sgbmavram01):** the system `python3` (3.9) has a `cluster_info_bot` egg whose `utils` package
shadows the repo's, so run the test drivers with `python3 -S`. The key in the old checkout's `api_key.json`
(HF user `jakjak-hw`) gets a 404 on `heartwise/SigLIP-2_BaseEncoder`; Robert's HF token can read it.

**Assumed, not checked:** the README labels "GE MUSE style" and "CardioSoft style" for the two XML layouts.

**Risks:**
- #101, #89 and #117 went in without a human review.
- #118 and #119 were merged without a human review, on Robert's instruction.

## R, Recommendation

1. Post-merge review of #118 (Jacques), merged as `036669c`: new torch 2.11 CPU references, now the defaults. A
   second fresh build passes both checks at tolerance 0 (ECG 9/9, PNG 6/6, 0 differing values).
2. Post-merge review of #119 (Jacques), merged as `a479130`: `validate_cvd_container.bash` through the NGC
   entrypoint. With it the CVD validation passes on GPU (A5000, CUDA 13.4 via forward compatibility on driver 570).
3. Ask Jacques for a post-merge review of #101, #89 and #117, and close issue #78 (EfficientNetV2 thresholds).
4. Post-merge review of #116 (Jacques). Keep this file and the Notion page in step at each session close.
5. PACS-AI: deploy the WCR signal heads as a new inference model, following Jacques's onboarding flow
   (plan approved by Robert on 2026-12-13: https://claude.ai/artifact/GvxWDT417ur6Vk1ZRjdn5Z). Steps 1 to 3 are done
   in draft pacs-ai-backend #780 (`model-examples/DeepECG-SSL`): 50/50 decoded DICOM signals equal this repo's input,
   every probability equals this repo scoring the same ECG alone (max difference 0.0), verify-model PASS_WITH_SKIPS,
   34 tests. Questions for Jacques in #780: (a) preprocessing is cohort-dependent, so one ECG alone vs inside the
   batch of 50 moves outputs by up to 0.08 (LVEF < 50) and 0.10 (one pattern), 0 LVEF/AF flags and 2/3,800 pattern
   flags change: is one-ECG preprocessing the intended single-ECG behaviour? (b) `clean_and_process_ecg_leads`
   takes 84-87 s on at least 5 of the 50 ECGs (median 0.1 s); a speed-up should land here first. (c) performance
   figures for the model facts. Publish, deploy, dispatch and backfill each still need Robert's OK.
