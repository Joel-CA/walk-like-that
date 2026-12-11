# Running the reproduction loop in tmux

## Gated joint-training campaign (2026-11-02)

Use `supervisor.py training --plan runs/training_campaign/plan.json` for the
currently authorized 100STYLE + AMASS continuation. The old general-purpose loop
is stopped and its STOP marker is retained. The campaign also owns its lock, so
the two controllers cannot run concurrently. Do not restart `run --agent-mode auto`
for this training campaign.

The paper specifies **100 epochs** (Appendix A.1, PDF p15; A.3, p18). Five days
with AMASS is a hardware-dependent runtime estimate. This campaign completes that
epoch schedule under the repository's documented adaptation; it does not claim
paper-equivalent scores, unseen-style validation, or physics-policy completion.

- The controller polls Slurm every 30 minutes. Gemini summarizes bounded logs and
  scheduler evidence in planning/sandbox mode; it cannot authorize continuation.
- If Gemini is unavailable (including expired login), scheduler polling continues
  with an explicitly labeled controller summary. `monitor_health` records the
  outage; it does not assert model health. Gemini retries at the next normal poll.
  Its summary call is bounded by `--monitor-timeout` (default 120 seconds).
  Unknown scheduler states or obvious traceback/OOM messages trigger Codex review.
  SSH/controller failures and Codex review failures retain their existing gates.
- Every terminal job routes to Codex. Its configured CLI model reviews dataset,
  source and checkpoint identities, optimizer/model finiteness, fixed development
  probes, balanced sampling and both current and previous development curves.
- Codex must bind its approval to the job ID, completed epoch and checkpoint SHA256.
  The controller independently requires all integrity checks before submission.
  Quota exhaustion waits for Codex; there is no Gemini approval fallback.
- Initially continue in ten-epoch segments. After verified progress through epoch
  20, Codex may explicitly approve the cluster GPU maximum of 48 hours. Epoch counts
  are estimated conservatively from observed duration with one hour of margin,
  and never exceed epoch 100. Every later segment still receives a fresh review.
- Wall-time termination uses only the latest preserved checkpoint with both
  complete development reports. Failed/cancelled jobs, invalid evidence or a
  Codex hold stop the controller for human review; they are never blindly resumed.
- The trusted remote helper owns `sbatch`; agents never execute a submission.
  Exclusive request IDs and durable intent receipts prevent duplicate submission.
  An ambiguous SSH/sbatch outcome requires reconciliation, not another request.
- No learning-rate, loss, data, split, model, seed or sampling changes are authorized
  by this campaign. No final-test selection, extra experiments or physics jobs.

Runtime state, agent results, usage receipts and observations are retained under
`runs/training_campaign/`. The remote source and data snapshot remain frozen.
The local `scripts/slurm/training_campaign.py` is deployed separately; running
training code is not edited. The old general-loop context is not reused.

If `monitor_health.error` says Gemini login is required, run
`~/.gemini/bin/agy` in an interactive terminal and complete sign-in.
Unattended workers have no interactive stdin and cannot perform browser login.
The next monitoring poll tests the restored login automatically; no training
restart or new submission is needed. Do not erase state or reset submission receipts.

```bash
# Status automatically selects the active training campaign
python3 scripts/reproduction_loop/supervisor.py status
# Explicitly inspect the old, stopped loop
python3 scripts/reproduction_loop/supervisor.py status --controller legacy
# Full campaign state and last scientific review
cat runs/training_campaign/state.json
# Gracefully stop the campaign controller (does not cancel cluster jobs)
touch runs/training_campaign/STOP
# Start, only after reconciling an existing HUMAN/SUBMIT state and STOP marker
python3 scripts/reproduction_loop/supervisor.py training \
  --plan runs/training_campaign/plan.json --poll-seconds 1800
```

Codex uses its configured model with read-only sandbox and approvals disabled;
no permission bypass is used by either agent in campaign mode. CLI structured
results follow the [official non-interactive interface](https://learn.chatgpt.com/docs/non-interactive-mode).
The trusted controller performs only the exact preauthorized training operations.
The local machine must stay awake with cluster/VPN connectivity. Loss of access or
repeated agent/controller errors produces a saved HUMAN state; an existing Slurm
job continues independently. No external notifications are enabled by this mode.


The runnable supervisor is `scripts/reproduction_loop/supervisor.py`. It uses the installed Codex CLI and your existing CLI login. It does **not** inherit this chat, run inside cluster, or require an API key when your CLI already uses supported account authentication. No live loop has been started by installing these files.

The implementation uses documented [`codex exec --json`, `--output-schema`, and `--approve-for-me`](https://learn.chatgpt.com/docs/non-interactive-mode). CLI flags were checked against the installed version. Automatic approval review retains the workspace sandbox; there is no bypass flag. A rejected permission or missing capability pauses for a human. The prompt/policy is an operating guardrail, not a security boundary: the worker can edit workspace files. Run trusted code, keep sandboxing, and avoid concurrent edits to the same files.

## Start

From a normal terminal on this machine, connected to the institutional VPN:

```bash
cd <repo-root>
codex login status
ssh -o BatchMode=yes -o ConnectTimeout=15 hpc-login 'hostname'
python3 scripts/reproduction_loop/supervisor.py run --account-limits --token-budget 0 --max-actions 1
python3 scripts/reproduction_loop/supervisor.py status
```

The one-action run is a real model invocation, can perform the authorized micro-action, and consumes quota. Inspect its state, `REPRODUCTION_ACTIONS.md`, and the action directory before enabling continuous execution. It returns after one action even when that action requests human input or waiting. If it already asks a question, answer using `reply` below. Do not run another coding agent against the same files simultaneously.

Then run continuously:

```bash
tmux new -s wlt-repro
cd <repo-root>
python3 scripts/reproduction_loop/supervisor.py run \
  --account-limits --token-budget 0 --reserve-percent 5 --action-timeout 1800
```

Detach with **Ctrl-b, then d**. Reattach with `tmux attach -t wlt-repro`.
The model defaults to your CLI configuration; optionally add `--model YOUR_MODEL`.
Do not change the environment/config to bypass an approval failure.

## State and human feedback

In another terminal:

```bash
cd <repo-root>
python3 scripts/reproduction_loop/supervisor.py status
python3 scripts/reproduction_loop/supervisor.py reply \
  'Approve option B for the specified experiment only; keep the other choices unchanged.'
```

Reply text is guidance, not an automatic yes. The reply is tied to the current request ID; old replies cannot approve a new request. Approval is scoped to the question. In `HUMAN` the Python supervisor stays alive and polls the response file without invoking a model. Logs retain question/answer receipts. `reply` can also reject a proposal or request more evidence.

The policy requires human review of new scientific decisions absent from the paper. It also requests a consolidated decision before additional full runs relying on the existing provisional objective/heel/classifier/split/command assumptions. Current already-approved jobs may continue and be monitored. Infrastructure mechanics and ordinary tests do not need scientific approval.

States:

| State | Behavior |
| --- | --- |
| READY | Invoke one bounded model action |
| RUNNING | Persist intent/action directory before starting Codex |
| WAIT | Sleep outside the model for experiment readiness, local budget or service limits |
| HUMAN | Wait for your scoped reply; no model polling |
| COMPLETE | Exit after you accept a final paper-alignment report |

A proposed completion is converted to `HUMAN`. Only the exact reply `ACCEPT COMPLETION` to that completion request exits successfully. Ask for more work instead if the evidence is inadequate. The criterion includes the current reproduction plan's kinematics and physics scope; it cannot silently redefine success as low loss or merely finishing the adapted model.

## Token accounting and backoff

There are three different limits:

1. **Context size:** each micro-action starts a fresh ephemeral CLI session. Only the operating policy, last compact context card/next action and pending human feedback are injected. The worker reads relevant sections of the progress record and evidence as needed. It does not replay the entire chat.
2. **Optional local work budget:** `--token-budget 100000 --window-seconds 3600` allows 100,000 reported input-plus-output tokens per one-hour accounting window. The recommended account-aware command uses `--token-budget 0` to disable this independent threshold. Usage comes from CLI `turn.completed` events, not an LLM estimate. Cached input and reasoning counters are not added a second time. This is a scheduling threshold, not a dollar budget or your subscription's actual allowance. The supervisor checks between actions; **one action can overshoot the threshold**. Its 15-minute wall-time ceiling is not an exact token ceiling. No reliable per-request hard token cap is claimed for this CLI wrapper.
3. **Service/account limits:** `--account-limits` reads the documented `account/rateLimits/read` endpoint through a short-lived Codex app-server, using the existing login without inference. It checks the selected `codex` bucket before each action, including both returned windows (currently 300 and 10,080 minutes for this account). At 5% remaining or less in either window, it waits and refreshes metadata at most every five minutes; the actual reset timestamps are retained in `quota.json`. Metadata failures or unavailable windows pause for human review rather than inventing a balance. Other buckets can be selected with `--quota-bucket`; there is no inferred model-to-bucket mapping. API-key-only accounts may not expose these windows.

Reported runtime rate/usage failures still trigger exponential backoff (15 minutes up to six hours), honoring numeric retry hints if supplied. After eight consecutive retries the loop requests help. Billing/authentication problems go to HUMAN. No credits are bought or reset credits redeemed. Account percentages can change during an action due to other sessions; the between-action checks and 5% reserve are not a hard per-action or account-wide usage guarantee. Missing token telemetry still pauses successful actions for review; with the optional local budget enabled, it also reserves a whole local window conservatively.

No inference worker runs during experiment/budget/human sleeps. Account-quota waits briefly start a metadata-only app-server reader at recheck time; this does not start a model turn. By default idle experiments are rechecked at an agent-specified 15–60 minute interval. Useful independent implementation/analysis can proceed first. An indefinitely queued job is not automatically resubmitted. API spending controls, if applicable, should also be set in your account; this local wrapper cannot enforce a hard account-wide spend limit.

## Records, recovery and stopping

- `REPRODUCTION.md`: milestone status, decisions and evidence links.
- `REPRODUCTION_ACTIONS.md`: short intent/outcome micro-action journal.
- `runs/reproduction_loop/state.json`: atomic context, next action, waiting deadline and local usage window.
- `runs/reproduction_loop/ledger.jsonl`: action/usage outcomes.
- `runs/reproduction_loop/actions/<id>/`: prompt, CLI JSONL events, stderr and structured final response.
- `runs/reproduction_loop/human_replies.jsonl`: scoped human replies.

Runtime records are under ignored `runs/`, created with private file permissions. They may contain project details; do not publish them wholesale. No credentials should be printed by workers. The supervisor holds a process lock to prevent two copies from operating simultaneously. It does not lock out other IDE agents or human editors.

Graceful stop, after the current action:

```bash
python3 scripts/reproduction_loop/supervisor.py stop
```

To restart, remove the stop marker explicitly and rerun the same command:

```bash
rm -f runs/reproduction_loop/STOP
python3 scripts/reproduction_loop/supervisor.py run
```

**Ctrl-C** interrupts the local action. On restart the supervisor requests reconciliation of its files and remote side effects. A killed SSH client does not cancel a submitted Slurm job. Wall-time expiration also requires human recovery. Never blindly rerun an ambiguous job submission; inspect submission receipts and `sacct`/`squeue` first.

If the machine sleeps or loses VPN, tmux does not keep network access alive. Keep it awake, or run this supervisor on a trusted always-on host with the required workspace, CLI login, skills, SSH/VPN and W&B access. Do not install an always-on agent on a shared cluster login node without checking its permitted use.

## Validation

Six focused tests cover usage accounting, rate-versus-billing failures, scoped human replies and completion, result validation, a fake-CLI one-action lifecycle, and subprocess timeout termination. No real Codex invocation, remote job submission or W&B access is performed by these tests:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 .envs/walk-like-that/bin/python \
  -m pytest -q tests/test_reproduction_loop.py
```

Live CLI authentication/automatic-approval behavior still needs the initial one-action check above on your terminal.

## Terminal cannot find Codex / SSH channel failure

The IDE can expose its bundled Codex executable without adding it to your normal
terminal PATH. `run --codex-bin /absolute/path/to/codex` or the `CODEX_BIN`
environment variable selects an explicit executable. Check it with
`"$CODEX_BIN" login status`; run `"$CODEX_BIN" login` if authentication is needed.
Extension paths change on upgrade, so update the explicit path when needed, or use
an independently installed CLI from the [official installation guide](https://learn.chatgpt.com/docs/codex/cli).

For `exec request failed on channel 0`, a fresh connection succeeded in this setup:

```bash
ssh -o BatchMode=yes -o ConnectTimeout=15 -o ControlMaster=no -o ControlPath=none hpc-login hostname
```

The post-quantum warning is distinct from the failed command. If the fresh
connection also fails, investigate cluster access before running the worker.
A missing executable consumes no model tokens. The supervisor keeps HUMAN state;
after fixing setup, send a scoped `reply` before retrying. Bounded one-action runs
now return on launch failure or an existing human question; Ctrl-C during waiting
retains state without a traceback. Seven supervisor tests pass, including this regression.

### Verified cluster endpoint difference (2026-10-23)

The alias resolves to <cluster-ssh-ip> and <cluster-alt-ip>. A verbose, sanitized probe showed
.14 accepted public-key authentication but rejected remote command execution;
.13 successfully returned hostname and Slurm accounting. This distinguishes a
login-endpoint failure from a credential failure; the underlying server cause
has not been established. The worker policy now prefers the verified .13 route:

```bash
ssh -o BatchMode=yes -o ConnectTimeout=15 \
  -o ControlMaster=no -o ControlPath=none \
  -o Hostname=<cluster-ssh-ip> -o HostKeyAlias=<cluster-ssh-host> \
  hpc-login hostname
```

A separate sandbox ownership view made a root-owned system SSH configuration
symlink appear owned by nobody. Approved escalation avoided that check; do not
change the system file's permissions. Host-key verification remains enabled.

## Switching an existing local-budget wait to account-aware mode

If the loop is sleeping, press Ctrl-C in its tmux terminal first. Keep CODEX_BIN
exported. Inspect quota without running a worker:

```bash
python3 scripts/reproduction_loop/supervisor.py quota
python3 scripts/reproduction_loop/supervisor.py run \
  --account-limits --token-budget 0 --reserve-percent 5 --max-actions 1
```

The new process clears only the old unlabelled local-budget deadline when local
budgeting is disabled; it retains human feedback and experiment/service waits.
Do not delete state.json to reset quota. After the one-action check, remove
`--max-actions 1` for continuous operation. A live process needs restarting to load
these changes. If status is HUMAN, answer that question separately; quota capacity
does not authorize a scientific decision.

Official interface: [Codex app-server account rate limits](https://learn.chatgpt.com/docs/app-server).
The latest quota integration was verified against the real account metadata;
11 focused supervisor/quota tests pass. The previous statements that the wrapper
could not use a supported quota interface are superseded by this implementation.

## Telegram review notifications and replies (optional)

Create a dedicated bot by opening [@BotFather](https://t.me/BotFather) in Telegram
and sending `/newbot` ([official tutorial](https://core.telegram.org/bots/tutorial)).
Then run locally from the repository:

```bash
python3 scripts/reproduction_loop/telegram_notify.py
```

Enter the bot token at the hidden prompt; do not paste it into agent chats or
commit it. Open the bot link printed by the script, press Start, and send the exact
`/pair ...` challenge printed in your terminal. Setup waits up to five minutes.
It saves credentials and your private chat ID to
`~/.config/walk-like-that/telegram.json` with mode 600, outside the repository.
Use a dedicated bot without another polling consumer or webhook.

Stop the old supervisor with Ctrl-C, then restart inside your tmux session:

```bash
export CODEX_BIN="$HOME/.local/bin/codex"
python3 scripts/reproduction_loop/supervisor.py run \
  --model gpt-6-astra --account-limits --token-budget 0 \
  --reserve-percent 5 --action-timeout 1800 --telegram
```

Your existing state and quota handling are preserved. Only HUMAN review requests
are sent: the question and request ID go to Telegram, without raw experiment logs.
Use Telegram's **Reply** on the particular bot notification to answer. Plain
unthreaded messages, replies to old requests, other senders, and group messages
are ignored. Replies become scoped feedback for the next action; they are never
executed directly as shell commands. Exact `ACCEPT COMPLETION` still accepts a
pending completion review. Questions over 3,000 characters are truncated in the
notification and require reading/answering the full question in the terminal.

Polling runs every five seconds while waiting for review, without model calls.
The process must remain running to receive replies; `--max-actions 1` sends a
notification but does not keep a reply listener alive. Notification receipts persist
across restarts. A send that succeeds at Telegram but times out locally can cause
a duplicate notification; reply to the latest one. Network errors retry after
60 seconds and preserve terminal replies. The first queued terminal/Telegram
answer wins. Terminal fallback:

```bash
python3 scripts/reproduction_loop/supervisor.py reply 'Your scoped answer'
```

Omit `--telegram` to disable the integration. `--telegram-config PATH` selects
another privately owned configuration. Setup and transport use only Python's
standard library and the [Telegram Bot API](https://core.telegram.org/bots/api).
Mocked transport and supervisor tests pass; live delivery requires pairing first.

Telegram troubleshooting: polling failures now include a sanitized HTTP status or
exception type without credential URLs. Messages from the paired private chat
that fail reply validation receive an explanatory bot message; rejection metadata
(without message text) is recorded in `runs/reproduction_loop/telegram_events.jsonl`.
Use Reply on the original review question, not on the rejection explanation.

## GitHub updates

The user authorized ongoing GitHub synchronization on 2026-10-25. Worker policy
now requires reviewed commits and normal pushes to origin after coherent code or
progress milestones, with relevant validation. Each invocation rereads the policy;
no supervisor code change is needed. Idle polling does not create empty commits.
Source, tests, experiment summaries/configurations and progress Markdown are
published. Datasets, checkpoints, runtime logs/state, credentials, private messages,
and the supplied paper PDF stay out of Git. Divergence/authentication failures
preserve local work and are reported; force pushes are prohibited.


## Timeout recovery

The default hard limit is 1,800 seconds; keep micro-actions targeted at 5–10 minutes.
A timeout records the last completed event metadata and artifacts in `last_timeout`,
then schedules one fresh reconciliation action through the normal quota checks.
The original context and scoped feedback remain available. Recovery inspects files,
Git and remote job receipts before reporting the next safe action; it cannot submit
jobs, push Git or repeat external mutations. Local progress records may be updated.
A successful structured recovery clears the allowance for future independent actions.
A failed recovery requires human review; restarting the supervisor does not reset
that pending recovery. Unknown token usage remains null in the ledger, not a claim
that the interrupted action was free. Provider quota checks still apply.
Existing HUMAN questions are not automatically dismissed by upgrading. The current
legacy timeout pause was explicitly resumed under the user's recovery authorization.

Prefer the standalone CLI at `$HOME/.local/bin/codex` over a versioned VS Code extension path. Verify it with the supervisor `quota --codex-bin "$HOME/.local/bin/codex"` command before restarting. Restarting with a corrected executable preserves saved experiment state; answer an existing missing-executable HUMAN question with scoped recovery instructions.

## Action notifier and the training campaign

`action_notifier.py` now defaults to the campaign state when present, instead of
remaining attached to the old general-loop ledger. Use `--source campaign` to
pin it explicitly; `--source legacy --ledger PATH` retains legacy ledger support.
It forwards Gemini monitoring, Codex reviews, confirmed continuation submissions,
quota-review waits, errors, HUMAN holds and final completion. It makes no agent
calls and never approves training or consumes Telegram replies. Reply in the
assistant chat if a campaign hold needs recovery.

The existing `wlt-notifier-1` tmux pane runs the updated notifier with
`--source campaign`. Durable cursors and pending messages live in
`runs/action_notifier/cursor.json`. Startup skips historical campaign events; new
events are queued before delivery. Failed sends remain queued for retry, including
across restarts. As with most Telegram clients, an ambiguous send acknowledged by
the server before the client loses connection can produce a duplicate. No test
message or historical replay is sent during this migration.
