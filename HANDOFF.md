# HANDOFF: DeepECG_Docker

Last updated 2026-12-13 13:40 ET by Robert Avram (Claude Code session). Mirrored in Notion:
"handoff.md: DeepECG_Docker" under DeepECG Home.

## Current state

- `main` is at `511fa75` (AGENTS.md, #114). No open pull requests.
- Open issue: #78 (EfficientNetV2 thresholds still missing; see the README threshold table).
- Nothing is running for this repo: no tmux session, background job or GPU job.

## What the 2026-11-15 session did

| PR | Result | Notes |
| --- | --- | --- |
| #101 PDF inputs (Shreya) | Squash-merged `3f80e74` | Fixes added in `e15ddef`: non-default `/UserUnit` refused (3 tests), `scipy==1.17.1` pinned, README routing line. Host suite after merge with main: 412 passed, 1 skipped. |
| #89 CLSA incident CVD | Squash-merged `8fc245e` | Rebased; null hypertension cell is a row error; validation runner pulls a missing base image. CVD runs only from `Dockerfile.clsa-cvd`: the main image's fairseq-signals fork cannot strict-load its folds (reproduced), so the main `dockerfile` does not copy `clsa_cvd/`. Host suite: 433 passed, 2 skipped. Real-weight golden test passed on CPU with the host torch 2.14.0 nv26.08, Python 3.12 and `Jwoo5/fairseq-signals@f8f0ff1`: 22/22, 5 folds strict, within 1e-6. |
| #106 README inventory | Merged 2026-11-23 | Model inventory, input data formats, features. Later PRs (#108 DINOv3, #113 EchoNext) extended it. |
| #102 merge-gate skill | Merged 2026-11-23 | `.claude/skills/heartwise-merge-gate/SKILL.md`. |

#101 and #89 were merged with the admin bypass of the 1-approval rule, at Robert's request in the session.

## 2026-12-13 Docker checks (host sgbmavram01, Docker 2x GPU, driver 570 / CUDA 12.8)

Main at `cc6c022` plus the worker fix in `scripts/ecg_repro_worker.py` (this PR). Artifacts in
`~/deepecg-docker-build-runs/` on sgbmavram01.

| Check | Result |
| --- | --- |
| `docker build` of `dockerfile` | PASS, 3.5 min, image `deepecg-docker:main-cc6c022` |
| Repo tests inside that image | 467 passed, 4 skipped, 14 subtests passed |
| #101 `test_ecg_reproducibility.py` (50 ECGs, fresh `--no-cache` build) | Worker failed on main ("Configured models do not match the reference": #113 added `echonext`); fixed here. GPU run: preprocessing identical, WCR 4/4 bit-exact, BERT max 7.5e-7, EfficientNetV2 max 1.2e-4; passes at `--atol 2e-4`, not at 0 |
| #101 `test_png_reproducibility.py` (25 pages) | Runs end to end. Max diff 3.5e-6 (GPU) / 2.6e-6 (CPU); not 0 |
| #89 `validate_cvd_container.bash` | Image builds and passes its in-image asserts. GPU run impossible here: NGC 26.08 needs CUDA 13.4, host driver is 12.8. Same image run on CPU: PASS, 5 folds strict, artifact hashes match, max error 1.2e-7, single vs batch 0 |

Why not tolerance 0: both references were recorded before `c4ec1c7` (2026-11-27, torch 2.8 to 2.11,
transformers 5.10). `environment_identical` is false; the model code is main's.

Host gotchas: the system `python3` (3.9) has a `cluster_info_bot` egg whose `utils` package shadows the repo's,
so run the test drivers with `python3 -S`. The key in the old checkout's `api_key.json` (HF user `jakjak-hw`)
cannot read `heartwise/SigLIP-2_BaseEncoder`; use a key with `heartwise` org read access. On this host the
model folders are under `/mnt/data1/models`, not `/media/data1/models`.

## Not yet done (next steps)

1. Decide whether to re-record the ECG and PNG references for the torch 2.11 image (new files; the old ones
   are never overwritten) so the gate can go back to tolerance 0.
2. CVD on GPU needs a host whose driver supports CUDA 13.4, or a CVD base image built for CUDA 12.8.
3. Issue #78: EfficientNetV2 thresholds.
4. PACS-AI deployment of the signal models: plan in the 2026-12-13 session (not started).

## How to run the tests on the dev server (no Docker there)

The host Python 3.12 cannot import the lab fairseq-signals fork. Use Python 3.11 with `uv`:

```bash
uv venv -p 3.11 <venv> && VIRTUAL_ENV=<venv> uv pip install -r requirements.txt pytest
git clone https://github.com/HeartWise-AI/fairseq-signals <fs> && cd <fs> \
  && git checkout 980e705ce957c6f46b62f0ca2cfa2d846e112bae \
  && sed -i 's/"hydra-core<1.1"/"hydra-core==1.3.2"/; s/"omegaconf<2.1"/"omegaconf==2.3.1"/' setup.py \
  && VIRTUAL_ENV=<venv> uv pip install --editable .
ln -s <fs> fairseq-signals   # in the checkout; it is git-ignored
<venv>/bin/python -m pytest -q tests/
```

CLSA CVD real-weight test: system Python 3.12 (torch 2.14 nv26.08) with
`PYTHONPATH=<Jwoo5 fairseq-signals @ f8f0ff1>:.`, `CLSA_CVD_TEST_BUNDLE`, `CLSA_CVD_TEST_ENCODER` and
`CLSA_CVD_TEST_DEVICE=cpu` set. Do not use the `fairseq-signals` symlink for this test.

## Decisions

- 2026-11-15, Robert: CLSA CVD stays in its own Dockerfile (`Dockerfile.clsa-cvd`), an exception to "one Docker per modality".
- 2026-11-15, Robert: fix and merge #101 and #89 without waiting for Jacques's review.
- 2026-12-13, Robert: delete the merged branches. `clsa-cvd-task`, `issue_100/pdf-inputs`,
  `feat/ra-readme-model-inventory` and `feat/deepecg-png-siglip2` were deleted (local and remote); each tip was
  the head of an already-merged PR (#89, #101, #106, #85), so nothing was lost.
