---
name: summary
description: >-
  Summarize the current conversation and distill durable project knowledge,
  architecture decisions, environment/hardware facts, verified pitfalls, and
  current progress into the workspace auto-loaded knowledge base (AGENTS.md) so
  future conversations automatically inherit this context. Use whenever the user
  invokes /summary, asks to summarize the session into project memory/knowledge
  base, or wants to persist project conventions before running /compact or
  starting a new conversation.
---

# Project Knowledge Summary (`/summary`)

Distill durable, high-signal project knowledge from the current conversation and
merge it cleanly into the workspace's auto-loaded knowledge base (`AGENTS.md`),
so every future conversation in this repository automatically starts with full
project context.

## Rules

1. **Target file**: Always update `AGENTS.md` at the repository root. Antigravity
   automatically discovers and injects root `AGENTS.md` on every new
   conversation in this workspace (no YAML frontmatter).
2. **Merge, do not dump**: Read existing `AGENTS.md` first. Update stale facts
   in place and merge new findings into the matching sections — never turn
   `AGENTS.md` into a chronological chat log.
3. **Stay concise & within budget**: Keep `AGENTS.md` well under **16 KB**
   (Antigravity caps standalone rule files at 24,000 bytes). Prefer compact
   tables, bullet lists, and exact commands over long prose.
4. **Zero secrets**: NEVER write passwords, SSH keys, API keys, or tokens into
   `AGENTS.md`. Reference gitignored config file paths instead (for example,
   `configs/remote_policy_server_config.py`).
5. **Only durable, verified facts**: Capture decisions, architecture,
   environment/hardware constraints, CLI conventions, verified bugs/fixes, and
   current project status. Omit transient debugging dead-ends or temporary
   scratch paths.

## Procedure

1. **Inspect existing knowledge**:
   - Read `<repo_root>/AGENTS.md` (if it exists).
   - Optionally check `git log -n 5 --oneline` or `ROADMAP.md` if needed to keep
     current milestone status accurate.
2. **Extract updates from this conversation**:
   - **Project & Roadmap Status**: What milestones finished, what is currently
     in progress, and what comes next.
   - **Architecture & Key Files**: Newly added/moved tasks, modules, scripts,
     assets, and submodules.
   - **CLI & Workflow Conventions**: Flags, task aliases, data formats, and
     standard run commands.
   - **Environment & Hardware Constraints**: Conda environments, GPU/VRAM/disk
     limits, remote server paths (no credentials).
   - **Verified Pitfalls & Fixes**: Non-obvious version quirks, compatibility
     workarounds, or performance tricks that future turns must not regress.
   - **User Preferences**: Coding style, communication preferences, and safety
     boundaries.
3. **Write merged `AGENTS.md`**:
   - Preserve clear section headings and update the `Last Updated` date.
   - Remove superseded information instead of keeping contradictions.
4. **Verify**:
   - Run `wc -c AGENTS.md` to confirm size is comfortably under 20,000 bytes.
   - Confirm no credentials or private keys appear in `AGENTS.md`.
5. **Report to the user**:
   - Provide a brief bullet summary of what was added or updated in `AGENTS.md`.
   - Remind the user they can now run `/compact` to compress the current
     conversation (slash commands must be typed by the user in the chat UI) or
     start a fresh conversation directly.
