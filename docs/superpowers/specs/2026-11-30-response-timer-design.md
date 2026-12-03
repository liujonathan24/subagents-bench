# Response timers: "Respond now." interrupts

Status: draft for approval (2026-11-30). Two stacked PRs on `liujonathan24/subagents-bench`.

## Intent

The interactive benchmark measures how quickly an agent answers its user. Today an agent can reason
for minutes before its first reply. We want to put the agent under an explicit time limit: when a
timer runs out, the harness stops the LLM generation that is in progress and sends a new message,
**"Respond now."** Two eval configurations differ in **who sets the timer**:

- **user**: every user message asks for a reply within a fixed time (a hyperparameter);
- **self**: the model under evaluation sets its own timer with a tool.

The eval will run on a local model (vLLM) as well as on the hosted models.

## Goals, non-goals, anti-goals

- Goal: a harness-level timer that stops the orchestrator's streaming LLM call and delivers
  "Respond now.", with full records (when it was set, when it fired, which call it stopped).
- Goal: configs that turn on the user timer, the self timer, or both, and sweep specs that run them.
- Goal: a `vllm` provider so a local OpenAI-compatible server can be the evaluated model.
- Non-goal: patching vLLM or adding it as a dependency of the bench. The bench is a client:
  closing the stream already makes vLLM abort the request (and with prefix caching, the follow-up
  request reuses the KV cache).
- Non-goal: interrupting tools (a long `bash`), subagents, the arbiter, or the judge. Only the
  orchestrator's LLM generation is interrupted, as with today's message interrupts.
- Non-goal (follow-up): new analysis tables and plots for timer metrics.
- Anti-goal: changing anything for sessions without timers. Their requests, records and
  transcripts must stay byte-for-byte as they are now.

## Approaches

1. **Client-side timer on the existing interrupt path (chosen).** The harness already runs the
   orchestrator's call with a `CallCancel` (`llm.py`) and checks an `interrupt(cancel)` rule every
   0.2 s (`records.complete_stoppable`); `interactive.interrupt` uses it for arriving messages. A
   timer is one more trigger for that rule. It works for every provider, and on vLLM the closed
   stream aborts the request on the server.
2. Patch vLLM to inject "Respond now." into a running generation. Rejected: vLLM-only, a fork
   to maintain, and no gain over a new request with prefix caching.
3. Bound the generation with `max_tokens`. Rejected: it counts tokens, not seconds, and it cannot be
   triggered by an event that happens while the call is running.

## Design

### PR 1: the timer (harness mechanism)

- New `subagents_bench/timers.py`: a `Timer` record (`timer_id`, `source` = `user` | `self`,
  optional `msg_id`, `t_set`, `t_fire`, outcome) and a thread-safe `Timers` registry that uses the
  orchestrator's condition variable, so `wait` wakes up when a timer fires. API: `start(source,
  delay_sec, msg_id=None)` (replaces a pending timer with the same source and message),
  `cancel_for(msg_id)` (a `reply` to that message), `fired()`, `next_fire()`, `take_fired()`.
- `InteractiveOrchestrator(..., timers=...)` exposes `start_timer(...)`. Nothing starts timers in
  PR 1 except tests; PR 2 wires the configs. Without timers the interrupt rule is installed exactly
  as today, so non-timer sessions are unchanged.
- **Interrupt rule.** If a timer has fired and has not been delivered, the orchestrator's call in
  progress is stopped, unless the call has already started streaming a tool call. In that case
  the reasoning is over and the model is acting (often by calling `reply`), so it is allowed to
  finish. Timer interrupts ignore `interrupt_min_sec` and `interrupt_max_in_row`: each timer
  fires once, so it cannot cause a loop, and it does not count toward the message-interrupt streak.
  The existing message rule (`interactive.interrupt`) still applies alongside it.
- **Partial output is kept** (your choice). After a timer interrupt, whatever the call streamed
  (reasoning, then text) becomes an assistant turn ending in `[interrupted]`, and
  the next user message carries "Respond now.". The partial reasoning goes into the turn's visible
  content, not into `reasoning_content`. *Builder's call, reason:* chat templates (Qwen3,
  DeepSeek-R1 on vLLM) drop the `reasoning_content` of turns before the newest user message, and
  hosted Claude/GPT reject unsigned partial thinking. Visible text is the one form every
  provider keeps and accepts. It is capped at `tools.max_output_chars` (head and tail). Message
  interrupts keep today's behaviour: the partial output is dropped.
- **Delivery.** A fired timer is delivered like any other event, at the next step:
  `[m:ss elapsed] Message from the user (re #3):\nRespond now.` for a user timer, and
  `[m:ss elapsed] Your timer (set at m:ss) went off:\nRespond now.` for a self timer. If the timer
  fires during a tool, the message waits for the tool to end, as other messages do. If it fires
  during `wait`, `wait` returns at once.
- **Idle end.** With `end_when_idle`, a session does not end while a timer is pending: an
  unanswered message's timer still has to fire.
- **Records.** A new `timers.jsonl` with one record per timer (source, msg_id, t_set, delay, t_fire,
  outcome delivered | cancelled | pending at end, t_cancelled, t_delivered, step, the call it
  stopped). An interrupted call's record gets `interrupt_cause` (`timer` | `message`) and
  `kept_chars`. `episode.json` gets `n_timers`, `n_timers_fired` and `n_timer_interrupts`. Older
  trials with no `timers.jsonl` load as empty.
- `docs/DESIGN.md` gets a *Response timers* section. Tests: unit tests for `Timers`, and session
  tests that use a fake client that streams and can be cancelled (`tests/fakes.py` gains `cancel`
  support).

### PR 2: configurations for the eval (stacked on PR 1)

- `interactive.respond_within_sec` (null = off; needs `replies`): every user message ends with
  "Please reply within N seconds." The timer starts when the message is **sent**, not when it is
  delivered, because that is when the user's clock starts. "Respond now." fires
  `respond_now_lead_sec` before that deadline (default **10**; you said 5 or 10, and it is a
  hyperparameter), but only if the agent has not yet replied to that message. A reply cancels the
  timer. *Builder's call:* a status check counts as answered by a reply to any bug it lists, since
  it asks for replies to the bugs' own ids.
- `interactive.self_timer: true` adds the tool `set_timer(seconds, to?)`. When the timer goes off,
  generation is interrupted and the model gets "Respond now.". With `to` (a message id), a `reply`
  to that message cancels it. Setting a new timer for the same message (or for no message)
  replaces the old one. The time is capped at what is left of the session. There is no lead time:
  the timer fires exactly when the model asked. Both timers can be on at once.
- The prompt lists the tool, plus one sentence explaining the requested reply times (only when the
  feature is on).
- **`vllm` provider**: `provider: vllm`, plus `base_url` in the model config or `VLLM_BASE_URL`
  (default `http://localhost:8000/v1`). `VLLM_API_KEY` is optional. Preflight checks that the
  server answers instead of checking for a key. An example model config goes in
  `configs/vllm/models/`, and the README notes the server flags needed (`--enable-auto-tool-choice
  --tool-call-parser …`, `--reasoning-parser …`).
- Sweeps: `configs/sweeps/swe_interactive_timer.yaml` extends `final_levels.yaml` and runs the
  three settings (background_hinted, manager_background, manager_owner) at L2 (bugs, status
  checks, questions) × {`user_timer`, `self_timer`}: 6 conditions × 6 tasks = 36 sessions per
  model. Each condition's twin without a timer is `final_levels`'s `*_questions`. Also
  `swe_interactive_timer_smoke.yaml` (one task, short session). `respond_within_sec: 60` and
  `respond_now_lead_sec: 10` are set at the top of the sweep so they are easy to change.

## Left to the builder

The exact wording of the prompt sentences and tool descriptions, record field names beyond
those above, and test structure.
