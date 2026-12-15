# Mathesis — Agent Instructions

Mathesis is a LLM-driven course authoring tool. Users describe what they want; an LLM agent proposes diffs; users review and accept changes hunk-by-hunk.

---

## Configuration

`ModelConfiguration` in [src/config.py](../src/config.py) is a `pydantic-settings` `BaseSettings` that reads `src/.env`. The SQLite DB (`src/mathesis.db`) is resolved relative to `db.py` — it is **not** configurable.

## Commands

- Backend tests: `pip install -r requirements-dev.txt` then `python -m pytest` (uses a temporary DB per test, no LLM call).
- Lint/format: `ruff check .` and `ruff format --check .` (also run by pre-commit, together with markdownlint).
- Frontend (from `frontend/`): `npm test` (vitest), `npm run build` (`tsc -b` + vite). CI (`.github/workflows/ci.yml`) runs all of the above.

---

## Architecture

```text
src/                        ← Python / FastAPI backend
  main.py                   ← app entry, all endpoints, Agent construction
  agent.py                  ← Agent class: acompletion() and stream() (SSE generator), tool-call loop
  config.py                 ← ModelConfiguration (reads src/.env)
  prompts/system.md         ← system prompt (loaded by utils/prompts.py)
  agent_tools/
    tools_utils.py          ← @tool decorator: builds OpenAI JSON schema from Pydantic model
    storage/
      db.py                 ← get_db() context manager, init_db()
      db_tools.py           ← the three @tool functions (list/read/propose); propose applies search/replace edits
      schemas.py            ← Pydantic param models for each tool + CoursePath (filename/folder validation)
  schemas/schemas.py        ← FastAPI-layer Pydantic models
  utils/messages.py         ← LLM history → display messages, fork slicing
  utils/prompts.py          ← load_prompt()
tests/                      ← pytest (conftest.py patches the DB path and provides `client`)

frontend/src/
  App.tsx                   ← layout, resize panel logic
  store/                    ← three Zustand stores (chat, course, theme) — actions inside create()
  hooks/                    ← useChat (orchestration), useCourse (init), useContextMenuClose
  utils/export.ts           ← file / folder / project zip export
  components/
    ChatPanel.tsx           ← conversation list + streaming message view
    ChatMessageItem.tsx     ← single chat message
    FileView.tsx            ← Monaco DiffEditor with hunk accept/reject widgets + live Markdown preview
    Sidebar.tsx             ← course file tree with proposal indicators
    TabBar.tsx              ← open files tabs
    MarkdownRenderer.tsx    ← renders Markdown course content (KaTeX)
```

---

## Common Pitfalls

- **Monaco hunk race condition**: `onDidUpdateDiff` can fire before Monaco has computed diffs. A 300 ms timeout fallback exists in [FileView.tsx](../frontend/src/components/FileView.tsx) — do not remove it.
- **Hunk merge ordering**: `computeMergedContent()` must iterate hunks in **descending** line-number order to avoid index drift when splicing. Keep this invariant.
- **Folder prefix matching**: never use `LIKE prefix%` on paths (`_` and `%` are wildcards). Use `substr(col, 1, len) = prefix` as in `delete_folder` / `rename_folder`.
- **Path validation**: names taken from users or the LLM must go through `CoursePath` / `validate_path`. Any endpoint creating or moving a file/folder must call `ensure_parent_folders(db, path)` so no virtual folder lacks a row in `folders`.
- **New-file proposals**: `propose_course_update` only writes to `proposals` (never pre-inserts an empty row in `course_files`); `apply_changes` upserts `course_files` on acceptance.
- **Agent tool loop**: tool errors are returned to the LLM as a `tool` message (`Agent._run_tool_call`), never raised — a `tool_call` without its reply makes the stored conversation unusable.

## Coding style

Do not over-engineer. Keep it simple and goal-driven. Avoid unecessary abstractions.

### 1. Think Before Coding

If a strategy is provided but a simpler approach exists, say so. Push back when warranted.

### 2. Simplicity First

**Minimum code that solves the problem. Nothing speculative.**

- No features beyond what was asked.
- No abstractions for single-use code unless justified but ask first.
- No error handling for impossible scenarios.
- No test bloat. Only test what is needed to verify the requested change. Zero boilerplate testing for trivial code.
- If you write 200 lines and it could be 50, rewrite it.

Ask yourself: "Would a senior engineer say this is overcomplicated?" If yes, simplify.

### 3. Goal-Driven Execution

**Define success criteria. Loop until verified.**

Transform tasks into verifiable goals:

- "Add validation" → "Write tests for invalid inputs, then make them pass"
- "Fix the bug" → "Write a minimal test that reproduces it, then make it pass"
- "Refactor X" → "Ensure tests pass before and after"

For multi-step tasks, state a brief plan:

```text
1. [Step] → verify: [check]
2. [Step] → verify: [check]
3. [Step] → verify: [check]
```

Strong success criteria let you loop independently. Weak criteria ("make it work") require constant clarification.

### 4. AGENTS.md

When relevant, update this file with new instructions. This is especially important for documenting new `## Architecture details` and `## Common Pitfalls`.
