# HANDOFF: DeepECG_Docker

Last updated 2026-12-13 11:15 ET by Robert Avram (Claude Code session). Mirrored in Notion:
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

## Not yet done (next steps)

1. Run the in-Docker reproducibility checks for #101 (`scripts/test_ecg_reproducibility.py`,
   `scripts/test_png_reproducibility.py`, CPU, fresh `linux/amd64` build). Needs a host with Docker.
2. Run `validate_cvd_container.bash` for #89 (docker build of `Dockerfile.clsa-cvd` plus a GPU run).
   Inputs: weights `/media/data1/models/DeepECG-SSL/DeepECG_SSL_WCRv2_CLSA_CVD_v1/weights`, encoder
   `/media/data1/models/DeepECG-SSL/wcr-v2/deepecg-ssl-v2-wcr-amp-preserved-encoder.pt`, an empty output folder.
3. Issue #78: EfficientNetV2 thresholds.
4. Local branch cleanup on the dev server: `clsa-cvd-task`, `issue_100/pdf-inputs` and
   `feat/ra-readme-model-inventory` are merged (squash); the remote `issue_100/pdf-inputs` still exists.
   `feat/deepecg-png-siglip2` is 25 commits behind main and holds 3 unmerged commits: check with its author before deleting.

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
