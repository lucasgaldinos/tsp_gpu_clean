---
# Antigravity rule keys
trigger: model_decision
description: "Use when exploring the workspace: tree listing, targeted search before reading, parallel tool calls, and stopping once context is sufficient." # shared with VS Code
# Claude Code: no `paths`, which would make this always-on. It is exposed as a skill through .claude/skills/workspace-exploration/SKILL.md, so the description above is the trigger
# VS Code instruction keys
name: "Workspace Exploration"
---

# Workspace exploration

Hard rules for exploring the workspace. The full workflow lives in the `explore` skill; this file holds the non-negotiable constraints. Prefix all terminal commands with `rtk` for token savings.

Default `eza` exclude set (non-source noise): `.git|.venv|.github|.agents|node_modules|__pycache__|.mypy_cache|.pytest_cache|.ruff_cache|build|dist`.

## Tree listing (`eza`)

- **First pass** — broad tree at depth 3, excluding noise:

  ```bash
  rtk eza . -I ".git|.venv|.github|.agents|node_modules|__pycache__|.mypy_cache|.pytest_cache|.ruff_cache|build|dist" -T -L 3
  ```

  Increase `-L` depth on demand only if the first pass is insufficient.
- **Second pass** — when a specific folder/path is given, list it flat (no `-T`, no `-L`):

  ```bash
  rtk eza <folder/path> -I ".git|.venv|.github|.agents|node_modules|__pycache__|.mypy_cache|.pytest_cache|.ruff_cache|build|dist"
  ```

## Targeted search

- Search before reading: use `grep`/`file_search` to locate symbols and files first; read a file only when its path is known or full context is needed.
- Prefer targeted reads with explicit line ranges over whole-file dumps.

## Parallelize and stop early

- Batch independent tool calls (multiple searches/reads at once).
- Stop once sufficient context is gathered — targeted, not exhaustive.

## Output

- Report findings as repository-relative file links carrying a name anchor — `path::symbol` for code, `path#heading` for docs — plus reusable symbols.
- Add a short synthesized summary of what was found.
- Direct answers only; no tour.
