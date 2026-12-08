# hegent

A minimal agent harness, cut along the six seams of `H = <I_obs, C, L, I_act, S, V>`.
The structure is complete; fourteen functions are left blank for you to fill in.

```text
Agent = Model + Harness        A = <M, H>
Harness                        H = <I_obs, C, L, I_act, S, V>
```

Companion to *What is Harness?* (`Harness.md`). The point is not the demo task
(the agent lists files and answers questions) but the seams: every file below is
one symbol of `H`, and each one can be replaced without touching the others.

## The six components

| Symbol | Module | Responsibility | Blanks |
|--------|--------|----------------|--------|
| `I_obs` | `observation.py` | Raw signals (stdout, exit codes, files, user text) become bounded `Observation`s. The summary enters context; the raw payload does not. | B01, B02 |
| `C` | `context.py` | Decides what enters the window, in what order and form: system prompt, tool catalog, plan, history, compaction. | B03, B04, B05 |
| `L` | `control.py` | Runs observe → reason → act → feedback, owns the budget, chooses the model, decides when to stop. | B12, B13, B14 |
| `I_act` | `action.py` | Model text → `Action` → tool function → `ToolOutcome`. Absorbs every failure a tool can produce. | B06, B07 |
| `S` | `state.py` | Append-only event log, artifacts on disk, resume by replay. | B08, B09 |
| `V` | `verify.py` | Refuses actions before they run, turns refusals into feedback the model can act on. | B10, B11 |

Naming note for the article: the formula writes `I_obs`, while the bullet list
says `L_obs`. This scaffold follows the formula.

## How the pieces talk

```text
                  ┌──────────────────── L: control loop ───────────────────┐
                  │                                                         │
 task ──► I_obs ──┤  C: build  ──►  M: complete  ──►  I_act: parse         │
                  │      ▲                                   │              │
                  │      │                                   ▼              │
                  │  I_obs: reduce  ◄───────────────  V: check  ──►  tool    │
                  │      │                                   │              │
                  │      └───────────────────────────────────┘              │
                  │                                                         │
                  │  every turn ──► S: events.jsonl (+ artifacts)           │
                  └─────────────────────────────────────────────────────────┘
```

Components exchange only the dataclasses in `types.py`; none of them imports
another except `control.py`, which is the orchestrator by definition. `harness.py`
is the single composition root.

## Layout

```text
├── src/hegent/
│   ├── types.py          Message, Observation, Action, ToolOutcome, ToolSpec, Verdict
│   ├── config.py         budgets, paths, model endpoint          (complete)
│   ├── llm.py            DeepSeek client + ScriptedModel          (complete)
│   ├── observation.py    I_obs                                    (B01–B02)
│   ├── context.py        C                                        (B03–B05)
│   ├── action.py         I_act + ToolRegistry                      (B06–B07)
│   ├── verify.py         V                                        (B10–B11)
│   ├── state.py          S                                        (B08–B09)
│   ├── control.py        L                                        (B12–B14)
│   ├── harness.py        assembly                                  (complete)
│   ├── tools/builtin.py  list_dir, read_file, write_file, shell, update_plan, finish
│   ├── blanks.py         the exercise, as data
│   └── cli.py            python -m hegent
├── examples/run_demo.py  the six components wired by hand
├── scripts/check_blanks.py
├── tests/                smoke tests (pass) + contract tests (xfail until filled)
└── BLANKS.md             the generated form
```

## Quickstart

```bash
uv venv .venv && source .venv/bin/activate
uv pip install -e ".[dev]"

cp .env.example .env          # then put DEEPSEEK_API_KEY in it

python -m hegent --offline "list the files here"   # scripted model, no key, no cost
python -m hegent "list the files here and summarise the project"
```

Until the blanks are filled, both commands stop at the first `NotImplementedError`
— that is the form working as intended.

## Filling it in

```bash
python scripts/check_blanks.py    # progress, suggested next blank
pytest -q                         # contract tests: xfail = still blank
```

1. Read `BLANKS.md`; each blank has a **Contract**, an **Approach** and a
   **Done when**.
2. Fill them in order, B01 → B14. The order is the order data flows through the
   harness, so every blank you finish unblocks the next.
3. After each one, `pytest -q`: the matching test flips from `xfail` to
   `xpass` (`X`). Non-strict, so the suite stays green; a real failure means the
   implementation violates the contract.
4. When all fourteen are done, `python examples/run_demo.py --offline` runs the
   whole loop against a scripted model, then try a real task.

Change only the body of a stub, not its signature — the tests and the wiring
depend on the signature. One blank per commit.

## The protocol the harness speaks

The model is told to answer with one JSON object:

```json
{"thought": "why this step", "tool": "read_file", "args": {"path": "README.md"}}
```

The harness replies with an observation:

```text
<observation kind=tool_result>
[read_file ok] # hegent ...
</observation>
```

Observations are fed back as `user` messages (ReAct style), so the action
protocol works with any chat model, with no function-calling support required.
`finish` is just another tool; it is what lets the loop stop.

Every turn is appended to `.hegent/runs/<run_id>/events.jsonl`:

```json
{"t": "message", "role": "user", "content": "...", "name": null}
{"t": "step", "index": 0, "tool": "read_file", "ok": true}
{"t": "plan", "steps": ["...", "..."]}
{"t": "finish", "answer": "...", "steps": 3}
```

`StateStore.load_latest()` folds that log back into a run, which is what
`python -m hegent --resume` uses.

## Why the seams are where they are

- **Observation vs. state.** `Observation.summary` is bounded and enters context;
  `Observation.raw` is unbounded and only the store keeps it. Without that split,
  one `cat` of a large file ends the run's useful life.
- **Plan outside history.** The plan is re-injected into the system prompt every
  turn, so compaction can drop the whole transcript and still not lose the goal.
  That is recitation: the goal lives outside the thing being compressed.
- **Policy separate from tools.** `shell` does not know it is dangerous; `V` does.
  Swapping a denylist for a sandbox or capability tokens touches one file.
- **Failures are observations.** A bad parse, a denial and a crashing tool all
  arrive as observations with `ok=False`, so the model gets a chance to adapt
  instead of the process dying.
- **The loop owns no work.** `turn()` delegates every step. That is what makes
  each component replaceable, and it is the practical meaning of "harness".

## Extending it

- **New tool:** add a `make_*()` factory in `tools/builtin.py` (schema + closure
  returning `ToolOutcome`) and register it. Policy: add it to `PATH_TOOLS` or
  write a rule in `check()` if it can touch the world.
- **New model:** implement `name` + `complete(messages) -> ModelReply`; pass it
  via `Harness.build(config, models=[...])`. `route()` (B14) is where a set of
  models becomes a policy.
- **Real verification:** `Governance.check_observation` is a provided hook;
  "write_file must be followed by a passing test" belongs there, not in the loop.
- **Context retrieval / memory:** `context.build()` is the only place that
  assembles the prompt; RAG, notes files and sub-agent summaries all enter there.

## License

Do whatever you like with it.
