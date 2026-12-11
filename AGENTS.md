# AGENTS.md: DeepECG_Docker

Guidance for AI coding agents (Claude Code, Codex, Cursor…) and people working in this repository.

<!-- heartwise-agent-rules:start. Managed block: the source of truth is Notion (HeartWise Repository Rules, HeartWise AI Skills). Update it there and here together. -->
## HeartWise lab rules and skills

These rules apply to people and AI agents (Claude Code, Codex, Cursor…) working in this repository.

- **Rules**: Notion [HeartWise Repository Rules (people and AI agents)](https://app.notion.com/p/4180855e87b6819e95bbe3ac8acd27c2).
  - Work on a branch (`feat/<initials>-<short-description>`) and open a draft PR.
  - Never fork, copy into a new repo, create a repo or push to a personal account without Robert's explicit OK.
  - Never push to the default branch. Keep PRs single-scope.
- **Skills**: the source of truth is the Notion database [HeartWise AI Skills](https://app.notion.com/p/3ca0855e87b680288aa5c479685160e4). The Git mirror is [HeartWise-AI/heartwise-skills](https://github.com/HeartWise-AI/heartwise-skills) (`./install.sh` copies the skills into `~/.claude/skills`). With the Notion connector, list them with `notion-get-enabled-skills` and load one with `notion-download-skill`. Load the matching skill before acting:

| Task | Skill |
| --- | --- |
| Creating or changing a dataset, a label or target file, a cohort or a split (versioned NAS file + Notion **Original Datasets** entry) | `heartwise-dataset-update` |
| Cloning, branching or starting work; any request to fork or create a repo | `heartwise-repo-setup` |
| Before opening or merging a PR in an inference repo (DeepECG_Docker, DeepECG-PNG, DeepCORO_CLIP…) | `heartwise-merge-gate` |
| Releasing a trained model (NAS, Hugging Face, Notion Models DB, PACS-AI) | `model-publishing`, `pacs-ai-model-deployment` |
| Reviewing a PACS-AI model PR or image | `pacs-ai-model-verification` |
| Multi-run model improvement, overnight experiments | `auto-research` |
| Debugging, QA, PR lifecycle, CI | `software-quality-lifecycle`, `diagnosing-bugs`, `tdd` |
| PHI, security, vendor or compliance work | `security-and-compliance-operations` |
| Protocols, manuscripts, grants, reviewer responses | `protocol-writing`, `manuscript-writing-tripod`, `cihr-grant-writing`, `respond-to-reviewers`, `no-ai-slop` |

- **Datasets**:
  - Never overwrite a dataset file: write a new versioned file next to it, and update its Notion Original Datasets entry (`heartwise-dataset-update`).
  - Datasets live in `/media/data1/datasets/<group>/<NAME>/` with a README; models in `/media/data1/models/<family>/`. Check for an existing copy before making one.
- **Never put PHI, patient identifiers, credentials or tokens** in git, Notion, Slack or agent memory.
- **Long or multi-session work** keeps a `HANDOFF.md` mirrored to a Notion page under the project home.
- Give times in Eastern time (America/Toronto).
<!-- heartwise-agent-rules:end -->
