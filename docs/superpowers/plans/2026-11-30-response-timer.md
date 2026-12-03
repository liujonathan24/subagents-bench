# Response Timers Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** When a timer runs out, stop the orchestrator's streaming LLM call, keep what it streamed, and send "Respond now.". The timer can be set by the user (a requested reply time) or by the model (`set_timer`).

**Architecture:** Add a timer trigger to the existing `CallCancel` interrupt path (`records.complete_stoppable`). A `Timers` registry shares the orchestrator's condition variable, so `wait` wakes up when a timer fires. PR 1 is the mechanism. PR 2 adds the configs, the `set_timer` tool, the `vllm` provider and the sweeps.

**Tech Stack:** Python 3.13, pytest, httpx; fake LLM clients in `tests/fakes.py`.

**Spec:** `docs/superpowers/specs/2026-11-30-response-timer-design.md`

## Global Constraints

- The message text is exactly `Respond now.`
- Sessions without timers send the same requests and write the same transcripts as before.
  Records only gain new fields: `interrupt_cause` on interrupted calls, and the `n_timers*` totals
  on interactive episodes.
- Only the orchestrator's LLM call is interrupted. Tools, subagents, the arbiter and the judge never are.
- PRs go to `liujonathan24/subagents-bench`. PR 2's base is PR 1's branch.
- Run the tests with `.venv/bin/python -m pytest -q --ignore=tests/test_llm_live.py`.

## Review Focus

- A timer fires while the call is already streaming a tool call: the call is not stopped. A `reply` to the message cancels the timer, even after it fired, as long as it has not been delivered yet.
- A timer fires before its message is delivered (the agent is in a long tool): the message and "Respond now." arrive together.
- A reply to a bug that came before a status check was sent must not cancel that status check's timer. Timers whose `t_set` is in the future are never cancelled.
- A timer fires before any chunk has streamed: no assistant turn is added, and "Respond now." is still delivered.
- `end_when_idle` must not end a session while a timer is pending.

---

## PR 1: `feat/response-timer` (base `main`)

### Task 1: `Timers` registry and timer records

**Files:** Create `subagents_bench/timers.py`, `tests/test_timers.py`. Modify `subagents_bench/records.py` (KINDS gains `"timers"`, and finalize writes `n_timers`, `n_timers_delivered`, `n_timer_interrupts` for interactive episodes), `tests/fakes.py` (`assert_consistent` checks timer call ids and counts).

**Interfaces (produces):**
- `Timer` dataclass: `timer_id, source ("user"|"self"), t_set, t_fire, msg_id: int|None, cancel_on: frozenset[int], outcome: str|None, t_end, step, call_id, kept_chars`.
- `Timers(rec, cv)` with these methods:
  - `start(source, delay_sec, *, msg_id=None, cancel_on=None, t_set=None) -> Timer`. A timer with the same `(source, msg_id)` replaces the earlier one, which gets outcome `replaced`.
  - `on_reply(msg_id, now) -> list[Timer]`: outcome `cancelled`. Applies only to timers that have started and are not delivered.
  - `fired(now) -> bool`, `next_fire() -> float|None`, `any_pending() -> bool`.
  - `mark_interrupt(call_id, kept_chars, now)`, `take_fired(now, step) -> list[Timer]` (outcome `delivered`), `close(now)` (outcome `session_ended`).
- Each timer writes one `timers.jsonl` record when it ends.

- [ ] Write the unit test `test_timers_start_replace_cancel_fire_and_close`: replace, cancel, future-`t_set` immunity, fire order, records written once each.
- [ ] Run it: it fails (no module).
- [ ] Implement `timers.py` and the records.py and fakes changes.
- [ ] Run it: it passes. Then run the full suite: it passes.

### Task 2: the interrupt, keeping the partial output, and delivery

**Files:** Modify `subagents_bench/llm.py` (`CallCancel.cause`, `CallCancel.streamed() -> tuple[str, str]`), `records.py` (the interrupt callable may return a cause string; the call record gets `interrupt_cause`; `e.cancel` is attached), `orchestrator.py` (an `_on_interrupted(e, call_id, step)` hook and `last_interrupt_cause`), `interactive.py` (`timers: bool = False` kwarg, `start_timer(...)`, `_interrupt_rule`, wiring for `_deliver`, `_wait`, `_nothing_left`, `_reply` and `_finish_records`), `prompts.py` (`RESPOND_NOW`, `timer_event(...)`, `partial_turn(reasoning, text, cap)`), `tests/fakes.py` (`FakeClient.complete(..., cancel=None)` streams reasoning, then text, then tool calls at `Reply.tool_at`, and raises `CallInterrupted` when cancelled).

**Rules:**
- A fired, undelivered timer stops the call unless `cancel.in_tool_call`. There is no minimum call age and no limit on interrupts in a row. Timer interrupts do not change `in_row`.
- On a timer interrupt, `partial_turn` becomes an assistant message recorded with the call's `call_id`: reasoning, then text, joined by a blank line, cut to `tools.max_output_chars` (head and tail), followed by `\n\n[interrupted]`. Nothing is added if nothing streamed.
- Delivery text: user timer `[m:ss elapsed] Message from the user (re #N):\nRespond now.` (without `(re #N)` when there is no msg_id). Self timer `[m:ss elapsed] Your timer (set at m:ss) went off:\nRespond now.` (with a message: `Your timer for #N (...)`).

- [ ] Write session tests in `tests/test_timers.py`:
  - `test_timer_interrupts_a_long_call_keeps_partial_and_sends_respond_now`
  - `test_timer_does_not_interrupt_a_tool_call_and_a_reply_cancels_it`
  - `test_timer_wakes_wait`
  - `test_pending_timer_keeps_an_idle_session_open`
  - `test_message_interrupt_drops_partial_and_records_its_cause`
  - `test_timer_firing_before_any_chunk_adds_no_turn`
- [ ] Run them: they fail.
- [ ] Implement.
- [ ] Run them, then the full suite: everything passes.
- [ ] Update `docs/DESIGN.md` (a *Response timers* section after *Interrupts*) and `docs/DATA.md` (`timers.jsonl`, `interrupt_cause`, the episode totals).
- [ ] Commit, push, and open PR 1.

## PR 2: `feat/response-timer-configs` (base `feat/response-timer`)

### Task 3: config knobs, user timers and `set_timer`

**Files:** Modify `config.py` (`respond_within_sec: float|None = None`, `respond_now_lead_sec: float = 10.0`, `self_timer: bool = False`, with checks), `prompts.py` (`request_text(..., within=None)` appends `\n\nPlease reply within {within:g} seconds.`; a `set_timer` tool line; a note explaining requested reply times), `interactive.py` (`timers=None` means "from config"; at `run` start, a user timer for every hint with a msg_id: `t_set = t0 + t_offset`, `delay = within - lead`, `cancel_on = {msg_id}`, plus the bug ids a status check lists; `SET_TIMER_SPEC` and `_set_timer`). Tests go in `tests/test_timers.py`.

**Config checks:** `respond_within_sec` is null or a finite number > 0 and needs `replies`. `0 <= respond_now_lead_sec < respond_within_sec`. `self_timer` is a bool.

- [ ] Write the tests:
  - `test_timer_config_checks` (parametrized)
  - `test_request_text_states_the_requested_reply_time`
  - `test_prompt_lists_set_timer_only_with_self_timer`
  - `test_user_timer_fires_for_an_unanswered_message_and_not_for_an_answered_one`
  - `test_status_check_timer_is_cancelled_by_a_reply_to_a_listed_bug`
  - `test_set_timer_interrupts_and_validates_arguments`
- [ ] Run them: they fail. Implement. Run them: they pass.

### Task 4: the `vllm` provider and the sweeps

**Files:** Modify `config.py` (`PROVIDERS` gains `vllm`; `ModelConfig.base_url: str|None = None`, allowed only with vllm), `llm.py` (`PROVIDERS["vllm"]`, `OPTIONAL_KEY`, `chat_url(cfg)`: `base_url` or `$VLLM_BASE_URL` or `http://localhost:8000/v1`, plus `/chat/completions`; the `Authorization` header is sent only when a key is set), `sweep.py` (preflight skips the key check for vllm; the ping checks the server). Create `configs/vllm/models/qwen3-32b.yaml`, `configs/sweeps/swe_interactive_timer.yaml` (extends `final_levels.yaml`; L2 × three settings × {user_timer, self_timer}; `respond_within_sec: 60`, `respond_now_lead_sec: 10`) and `configs/sweeps/swe_interactive_timer_smoke.yaml`. Add `.env.example` lines, a README section, and the DESIGN.md config text.

- [ ] Write the tests:
  - `test_vllm_url_and_optional_key` (an httpx `MockTransport`)
  - `test_base_url_only_with_vllm`
  - `test_timer_sweeps_load`: both sweeps load, with the condition names and knobs above, and `--model configs/vllm/models/qwen3-32b.yaml` applies
- [ ] Run them: they fail. Implement. Run them, then the full suite: everything passes.
- [ ] Commit, push, and open PR 2 against `feat/response-timer`.
