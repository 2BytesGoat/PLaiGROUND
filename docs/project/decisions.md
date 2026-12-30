# Decisions

Dated decisions for PLaiGROUND, newest last. Earlier decisions live in the
dated audits under `docs/audit/`; this log starts with the repo-brief
migration. Each entry says what changed and links the evidence it came from.

## 2026-11-02 — Adopt repo-brief as the map and context layer

**Context.** The repo had two local tools of its own:
`tools/repo_index.py` regenerated `docs/code-map.md` plus a gitignored
`.cache/repo-index.json`, and `tools/context.py` ranked that cache, including
`runs/`. Both Godot repos now vendor `repo-brief` at
`tools/vendor/repo-brief`, so this repo was maintaining a second implementation
of the same idea.

**Decision.** `repo-brief` is the only map and context layer here.
`make index` writes the committed `.repo-brief/map.md`; `make context` ranks
committed code, experiments, docs and decisions; `make preflight` verifies the
map, profile, front doors, dates and references. The old indexer, the old
context tool, their test and the generated `docs/code-map.md` move to
`archive/2026-11-02-repo-brief/`.

**Tradeoff.** `make context` no longer ranks `runs/`. That tree is local,
gitignored, and about 43 GB; a committed map cannot include it without
becoming machine-specific. `make brief` and `make run` remain the run view.

**Evidence.** [C-2026-11-02-01](../meta/capture/2026-11-02.md#c-2026-11-02-01)
— the owner asked for repo-brief here and chose the full swap.

## 2026-12-30 — One tool to look at any AI

**Context.** To find out whether the new AI needs its downward feelers, three throwaway scripts
scrambled its inputs, read its connections and drew what it sees. The owner expects to use them more
often and asked for them here, and generic.

**Decision.** `tools/inspect_ai.py` does all three, for every AI trained in the game's room gym and
for the AI in the game. It works on blocks of inputs, so a new block needs no change here. The rooms
and the gym stay in the game repo, because they run the game's own code; this repo borrows them.

**Tradeoff.** AIs that read other lists, such as the old 58 or 188 values, cannot be looked at:
the room gym does not make those. The tool says so.

**Evidence.** [C-2026-12-30-01](../meta/capture/2026-12-30.md#c-2026-12-30-01).
