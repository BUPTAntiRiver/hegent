# Fill in the blanks

The harness is `H = <I_obs, C, L, I_act, S, V>`. Fourteen functions are left blank, ordered the way data flows through the loop. Everything around them -- types, wiring, tools, config, CLI, event schema -- is written.

```bash
python scripts/check_blanks.py        # what is still open
python scripts/check_blanks.py --md > BLANKS.md   # regenerate this file
pytest -q                            # contract tests xfail while blanks are open
```

**Rules.** Each stub raises `NotImplementedError` carrying its id. Keep the
signature, change only the body. One blank per commit lets `git diff` tell the
story of the harness.

| # | Component | Function | Exercise |
|---|-----------|----------|----------|
| B01 | I_obs | `ObservationInterface.clip` | Bound one observation's size |
| B02 | I_obs | `ObservationInterface.from_tool_result` | Turn a raw tool outcome into an Observation |
| B03 | C | `ContextManager.build_system` | Compose the system prompt |
| B04 | C | `ContextManager.build` | Assemble the per-turn message list |
| B05 | C | `ContextManager.compact` | Compress history under budget |
| B06 | I_act | `ActionInterface.parse` | Decode an action from model text |
| B07 | I_act | `ActionInterface.dispatch` | Execute an action without letting it crash the run |
| B08 | S | `StateStore.save_artifact` | Persist a produced file |
| B09 | S | `StateStore.load_latest` | Rebuild a run from its event log |
| B10 | V | `Governance.check` | Refuse what must not run, before it runs |
| B11 | V | `Governance.repair` | Turn a denial into something the model can use |
| B12 | L | `ControlLoop.turn` | One full observe-reason-act-feedback cycle |
| B13 | L | `ControlLoop.should_stop` | Decide when to give up |
| B14 | L | `ControlLoop.route` | Choose the model for this turn |

---

## I_obs · Observation interface

### B01 · Bound one observation's size

`src/hegent/observation.py` → `ObservationInterface.clip`

**Contract.** Short text comes back unchanged; long text is cut to at most `limit` characters, both ends survive, and the cut is visible to the reader.

**Approach.** Split the budget into a head and a tail (60/40 works), and put a marker like '... [truncated N chars] ...' between them. Keep the tail: tracebacks and failing assertions live at the end of output. Subtract the marker's own length from the budget so the result really is <= limit.

**Done when.** len(clip('x' * 10_000, 500)) <= 500, and the final characters are still there.

### B02 · Turn a raw tool outcome into an Observation

`src/hegent/observation.py` → `ObservationInterface.from_tool_result`

**Contract.** class='tool_result', ok mirrored, summary = clipped output behind a one-line header naming the tool (and exit code when there is one), raw kept out of the summary, meta holds tool/exit_code/byte count.

**Approach.** Header first: '[shell exit=1]' or '[read_file ok]'. Then self.clip(outcome.output). Put the whole ToolOutcome in raw, and in meta record at least the tool name and len(outcome.output). The model must be able to tell success from failure from the header alone.

**Done when.** A failing outcome yields ok=False and a header that says so; raw is the untouched outcome.

---

## C · Context manager

### B03 · Compose the system prompt

`src/hegent/context.py` → `ContextManager.build_system`

**Contract.** Fill the $TOOLS, $TASK and $PLAN slots of SYSTEM_TEMPLATE; render the plan as a numbered list or an explicit '(none yet)'; return exactly one Message(role=Role.SYSTEM, ...).

**Approach.** Use str.replace for the slots ($TOOLS = self.tool_catalog(specs)). Number the plan with enumerate(plan, 1). Keep everything except $PLAN identical from turn to turn: a changing prefix invalidates the provider's prompt cache, which is your cheapest latency win.

**Done when.** The system message contains the task and every tool name; an empty plan renders explicitly.

### B04 · Assemble the per-turn message list

`src/hegent/context.py` → `ContextManager.build`

**Contract.** System message first, exactly once; history follows oldest to newest; if system + history exceeds the token budget, pass the history through compact() first; the history passed in is body-only.

**Approach.** body = [m for m in history if m.role is not Role.SYSTEM]; then compare self.estimate_tokens([system, *body]) with self.budget_tokens and compact when over. Return [system, *body] -- one line of assembly, and the budget check is the whole point of the method.

**Done when.** Small histories are returned intact; an oversized one is shortened, never dropped to nothing.

### B05 · Compress history under budget

`src/hegent/context.py` → `ContextManager.compact`

**Contract.** Return history unchanged when it is short; otherwise keep the newest recent_keep messages verbatim and replace everything older with one synthetic message that says how much was dropped and what was concluded.

**Approach.** dropped, recent = history[:-self.recent_keep], history[-self.recent_keep:]. One message in place of the prefix: '[Context compacted: N earlier messages omitted.]' -- optionally with a one-line conclusion. Do not summarise with a model call here if you want the offline demo to work.

**Done when.** The newest message is last and byte-identical to the input; the result is strictly shorter.

---

## I_act · Action interface

### B06 · Decode an action from model text

`src/hegent/action.py` → `ActionInterface.parse`

**Contract.** Find the first JSON object in the reply, accept the documented envelope or a bare {tool, args} object, validate tool/args/thought, keep the raw text, and raise ActionParseError with a readable message when there is no usable object.

**Approach.** Strip ```json / ``` fences with a regex, then scan for '{' and walk forward counting braces to find its match (skip braces inside strings). json.loads that slice. Validate: tool is a non-empty str, args is a dict (default {}), thought is a str (default ''). Fail with a sentence the model can act on, not a traceback.

**Done when.** Fenced JSON, bare JSON and JSON with prose around it all parse; garbage raises ActionParseError.

### B07 · Execute an action without letting it crash the run

`src/hegent/action.py` → `ActionInterface.dispatch`

**Contract.** Unknown tool and schema violations become failed ToolOutcomes; exceptions raised by a tool become failed ToolOutcomes naming the exception; a successful tool's own ToolOutcome (including data) passes through.

**Approach.** spec = self.registry.get(action.tool); guard None with a message listing self.registry.names(). Then self._validate(spec, action.args). Then try: return spec.fn(action.args) except Exception as exc: return ToolOutcome(ok=False, output=f'{action.tool} failed: {type(exc).__name__}: {exc}').

**Done when.** Unknown tool, missing argument and a raising tool all return ok=False; the loop continues.

---

## S · State and artifact store

### B08 · Persist a produced file

`src/hegent/state.py` → `StateStore.save_artifact`

**Contract.** Reject empty, absolute or '..' names; create parent directories; write str as UTF-8 and bytes verbatim; log an artifact event with the path relative to the run directory; return the absolute path.

**Approach.** pure = Path(name); if not name or pure.is_absolute() or '..' in pure.parts: raise ValueError. target = self.artifacts_dir / pure; target.parent.mkdir(parents=True, exist_ok=True); then write_text or write_bytes. Log with target.relative_to(self.dir) so the log is portable.

**Done when.** '../escape.txt' raises; 'notes/a.md' lands in artifacts/notes/ and shows up in events().

### B09 · Rebuild a run from its event log

`src/hegent/state.py` → `StateStore.load_latest`

**Contract.** Replay events() once into a ResumeState: messages -> history, count of step events -> step, last plan event -> plan, finish event -> finished and answer, first user message -> task. Unknown event types are ignored.

**Approach.** One pass, switch on event['t']. Parse roles with Role(event['role']). Count 'step' events for the step number -- do not trust the index field, the log may contain retries. Ignoring unknown types now is what lets you add event types later without breaking old runs.

**Done when.** After a scripted run, load_latest() reproduces its history, step count and answer.

---

## V · Verification and governance layer

### B10 · Refuse what must not run, before it runs

`src/hegent/verify.py` → `Governance.check`

**Contract.** Deny unknown tools, exhausted step budget, path arguments resolving outside the workspace, and shell commands matching the denylist; allow everything else. Every denial states a reason the model can act on.

**Approach.** Order the checks so the cheapest and most specific wins: tool name, then budget (step >= self.max_steps), then PATH_TOOLS paths via self._inside_workspace, then the command text lower-cased against self.shell_denylist. Return Verdict.deny('...') with a full sentence; Verdict.allow() at the end.

**Done when.** write_file /etc/passwd denied, write_file notes.md allowed, shell 'rm -rf /' denied, typos denied.

### B11 · Turn a denial into something the model can use

`src/hegent/verify.py` → `Governance.repair`

**Contract.** Two or three sentences: what was rejected, why (quote verdict.reason), and what to do instead (workspace root, safe alternative, or that the budget is gone).

**Approach.** Template it. Include self.workspace so the model can pick a legal path, and end by forbidding a verbatim retry -- otherwise the next turn is the same rejected call. Keep it under ~300 characters: it competes with the task for context.

**Done when.** The text names the tool, the reason and an alternative; it fits in two lines.

---

## L · Control loop

### B12 · One full observe-reason-act-feedback cycle

`src/hegent/control.py` → `ControlLoop.turn`

**Contract.** Build context, call the routed model, record the reply, decode the action, gate it, execute it, wrap the result as an observation, append it to history, return a StepOutcome. Parse errors and denials are feedback, not crashes.

**Approach.** Follow the seven numbered steps in the docstring. Keep one exit point: compute (action, observation, verdict) through the branches, then self._record(state, Message(Role.USER, observation.render())) and return StepOutcome(index=state.step, model=reply.model, thought=action.thought, action=action, observation=observation, verdict=verdict, prompt_tokens=reply.prompt_tokens, completion_tokens=reply.completion_tokens).

**Done when.** A malformed reply yields a reflection observation and the run continues; a denied action never runs.

### B13 · Decide when to give up

`src/hegent/control.py` → `ControlLoop.should_stop`

**Contract.** Return True to end the run for a reason other than an accepted finish -- repeated denials, repeated identical failing calls, a stalled plan -- and False to continue. Must not raise or mutate.

**Approach.** Cheapest defensible rule: the last three outcomes all have verdict.allowed False. A second one: the last two actions have the same tool and args and both observations are not ok. Without this, one confused model spends the entire step budget on the same rejected call.

**Done when.** A model that repeats a denied call stops after the third denial, well before max_steps.

### B14 · Choose the model for this turn

`src/hegent/control.py` → `ControlLoop.route`

**Contract.** Return one of self.models. Single-model harnesses return models[0]; multi-model harnesses route by something visible in state (step, plan, phase) and can explain the choice.

**Approach.** Single model: 'return self.models[0]' is complete. Multi-model: a defensible first split is planner on step 0 and worker afterwards. Write the reason in a comment -- routing nobody can explain cannot be evaluated or tuned, and that is the whole argument for the multi-model seam.

**Done when.** Every returned model is in self.models, and the loop code is untouched.

---

## After the last blank

1. `pytest -q` -- the contract tests stop reporting `xfail` and start reporting `xpass`.
2. `python examples/run_demo.py --offline` -- the loop runs with a scripted model.
3. `python -m hegent "list the files here"` -- now with a real model.
4. Break something on purpose: shorten `context_budget_tokens`, deny a tool, raise
   `max_steps`. A harness you cannot stress is a harness you do not understand.

