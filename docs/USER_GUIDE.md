# RunFleet user guide

RunFleet watches the Slurm clusters and GPU workstations you reach with `ssh` and shows their jobs, GPUs and hosts in
one terminal UI. This guide covers starting it, the screens, filtering, actions and what to do when a host misbehaves.
Configuration keys are in [CONFIG.md](CONFIG.md); the design and its reasoning in [DESIGN.md](DESIGN.md).

## Starting

| Command | What it does |
|---|---|
| `runfleet` | Monitors the hosts in `~/.config/runfleet/config.toml`. With no config on a terminal it lists the Host aliases of `~/.ssh/config`, lets you pick (`1-5`, `k2,lynx`, `all`, `d` for the demo), probes them read-only and writes the config. Hosts that do not answer right now (VPN off, a slow first login) are not saved; it prints the `runfleet hosts import … --write` command that adds them later. After that, manage hosts in **Settings** (`,`). A config whose hosts were all removed starts in Settings. |
| `runfleet HOST …` | Exactly these hosts this run (ssh aliases or config names), merged with matching `[[host]]` settings. Hosts not in the config yet are saved as soon as they answer or need a login (`general.remember_hosts`, on by default), with one notice; the next plain `runfleet` includes them. |
| `runfleet --demo` | A simulated fleet (Slurm clusters `k2`, `vega`, `lyra`; workstations `labstation`, `lynx`) behind the real parsers and UI. No network. `lynx` starts as "needs auth": press `c` to "log in". `--demo-seed N` picks another world. |
| `runfleet connect HOST` | Logs in once in this terminal (Duo, passwords and host-key questions appear here) with RunFleet's multiplexing, then exits. Later RunFleet sessions reuse the connection. On Windows (and with `mux = "session"`) it only checks the login: press `c` inside RunFleet instead. |
| `runfleet hosts list` | The configured hosts (with no config: how to create one). |
| `runfleet hosts import [--all \| ALIAS …] [--write]` | Probes aliases read-only (`BatchMode`, at most `max_parallel_ssh` at a time, one line per host as it answers) and prints what each one is (Slurm version, workstation, needs auth, unreachable). `--write` saves the usable ones (including hosts that only need a login) to the config; an existing file is appended to, never rewritten, and aliases already in it are reported as "already configured". Unreachable hosts are listed with the command to add them later. |
| `runfleet doctor [HOST …] [--reset]` | Per host: `ssh -G` summary, multiplexing mode, ProxyJump rewrite, master check, probe latency, detected profile, capabilities, missing tools, clock skew, GPU accounting. `--reset` closes RunFleet-managed ssh masters first. |
| `runfleet snapshot [HOST …] [--json] [--timeout SEC]` | Polls every host once and prints a table (your jobs by state; your GPUs: allocated GPUs on a cluster, `in use/total` on a workstation), or with `--json` a document with schema `runfleet.snapshot/1` (status, capabilities, jobs, GPUs, processes, nodes and partitions per host). |
| `runfleet status [HOST …] [--short \| --json]` | What the last RunFleet run saw, for your shell prompt or tmux status bar: your jobs by state, hosts that need you, and how old the data is. Reads only the cache — never ssh, never a write — in well under 150 ms. A table per host by default; `--short` one line, `R4 PD2 F1 · lynx:auth · 3m`; `--json` a `runfleet.status/1` document. See [In your prompt or status bar](#in-your-prompt-or-status-bar). |
| `runfleet update [--check] [--force]` | Updates RunFleet to the newest version on GitHub: finds out how it was installed (uv tool, pipx, a git clone), lists what changed since your version (from CHANGELOG.md), runs the matching command and prints the new version. `--check` only says whether a newer version exists; `--force` runs the update even when none is known (GitHub unreachable, or new commits without a new version number). A copy run with `uvx` or installed with plain pip prints the command to run instead. Exit `1` when the update failed. |
| `runfleet wait HOST:JOBID … [--timeout SEC] [--json]` | Waits until the jobs end, for scripts and agents (`runfleet wait k2:2332861 && ./eval.sh`). Polls just those hosts like an unattended RunFleet (normal cadence, 4× slower after 10 minutes, never paused), read-only, and prints every state change (`--json`: one `runfleet.wait/1` object per line). `k2:31270818` waits for every task of that array; `lynx:p642229` names a workstation task. Exit `0` all ended COMPLETED · `1` one ended otherwise (failed, cancelled, timeout, a task's unknown exit) · `2` `--timeout` passed · `3` error (unknown host or job, a host that needs a login — run `runfleet connect` first — or is unreachable for 10 minutes). |

Global options (anywhere on the command line): `-c PATH` config file, `--readonly` (every action disabled),
`--no-mouse` (terminal-native text selection), `--no-cache` (no warm start from `~/.local/state/runfleet/cache.sqlite`),
`--debug` (verbose log and a raw dump of every probe under the state dir's `debug/`; non-TUI commands print the
directory on stderr), `--version`.

Exit codes: `0` ok · `1` runtime error · `2` configuration or usage error · `3` no `ssh` client found (never with
`--demo`) · `4` `snapshot`/`doctor`: at least one host failed (unreachable, needs auth, a failed check). `wait` has its
own, above: every error, a bad configuration included, is `3` (an argument error caught by the parser stays `2`).
`status`: `0` a summary (even a stale one) · `1` no data · `2` usage (an unknown host, `--demo`, `--no-cache`).
`agent`: `0` ok · `4` partial · `1` no data / not found · `2` usage (below).

### In your prompt or status bar

`runfleet status` summarises what RunFleet last saw, straight from its cache (`~/.local/state/runfleet/cache.sqlite`),
so it is fast and costs the clusters nothing. The data is as fresh as the last RunFleet that ran on this machine: the
TUI saves it every 10 s, `runfleet snapshot` once.

```console
$ runfleet status --short
R4 PD2 F1 · lynx:auth · 3m
$ runfleet status
HOST   STATE                                     R  PD  F  AGE
k2     ok                                        3  1   1  3m
vega   ok                                        0  1   0  3m
lynx   needs_auth (permission denied (publicke…  1  0   0  2h stale
total                                            4  2   1  3m
```

`R4 PD2 F1` are your running, pending and failed jobs across the hosts (failed: within `general.recent_window`, 24 h
by default — the header's totals). `lynx:auth` lists the hosts that need you: `auth` (press `c` in RunFleet or run
`runfleet connect lynx`), `hostkey`, `down`, `dns`. Last comes the age of the newest data; past 10 minutes it reads
`14m stale` — RunFleet is not running, or paused after 2 hours without input. With no cache yet (or one that cannot be
read right now) it prints `no data` and exits `1`. The hosts are those of your config (enabled ones, in config order)
unless you name some; `--json` (schema `runfleet.status/1`) has the same numbers per host plus each host's state, error
and data time, for your own scripts.

tmux (`~/.tmux.conf`):

```tmux
set -g status-interval 15
set -g status-right '#(runfleet status --short) | %H:%M'
```

zsh (`~/.zshrc`), refreshed at most every 30 s and hidden while there is no data:

```zsh
zmodload zsh/datetime
typeset -g _rf_status='' _rf_at=0
_rf_precmd() {
  if (( EPOCHSECONDS - _rf_at >= 30 )); then
    _rf_status=$(runfleet status --short 2>/dev/null) || _rf_status=''
    _rf_at=$EPOCHSECONDS
  fi
}
autoload -Uz add-zsh-hook && add-zsh-hook precmd _rf_precmd
setopt prompt_subst
RPROMPT='${_rf_status}'
```

starship (`~/.config/starship.toml`):

```toml
[custom.runfleet]
command = "runfleet status --short"
when = "runfleet status --short >/dev/null"   # hidden while there is no data (exit 1); `when = true` saves a run
format = "[$output]($style) "
style = "dimmed"
```

### Using RunFleet from an AI agent (Claude Code, Codex, Copilot, Gemini, Cursor, …)

`runfleet agent` is a read-only command family made for coding agents: compact answers about your jobs, GPUs and
hosts, straight from RunFleet's cache (no ssh, about 0.1 s), with how old each piece of data is. Install the skill
once, so the agent knows when and how to use it:

```console
$ runfleet skill install
Installed the runfleet skill 0.8.0 in ~/.agents/skills/runfleet (created)
  read there by Codex, Pi, Copilot CLI, OpenCode, Gemini CLI, Cursor, Amp, Goose, Factory Droid, Windsurf, Cline, Warp and other agents that read ~/.agents/skills
Claude Code: ~/.claude/skills/runfleet → ~/.agents/skills/runfleet (symlink, created)
Trigger words: k2 vega lyra lynx labstation
Kept up to date automatically when RunFleet is upgraded
Permission rule: Bash(runfleet agent *)
…
```

**Where it goes.** One copy in `~/.agents/skills/runfleet/`, the shared skills folder that Codex, GitHub Copilot CLI,
Gemini CLI, OpenCode, Cursor, Amp, Goose, Factory Droid, Windsurf, Pi, Cline and Warp all read. Claude Code does not
read that folder, so it gets a link: `~/.claude/skills/runfleet` (or `$CLAUDE_CONFIG_DIR/skills/runfleet`) → the
copy. Copilot gets a link in `$COPILOT_HOME/skills` only when you set `COPILOT_HOME` (then it stops reading the
shared folder). Links are symlinks (on Windows: junctions, which need no admin rights; a copy as the last resort).
`--agent auto` (the default) links the agents it finds on this machine; `--agent all` every agent that needs a link;
`--agent claude,antigravity` exactly these (Antigravity CLI is only ever linked when you name it). Your configured
host names are added to the skill's description as trigger words. `--print` shows the skill without writing
anything.

**It stays up to date.** RunFleet keeps a record of what it installed (`skill.json` in its state directory) and
refreshes the skill whenever that is out of date: after `runfleet update`, after the install lines, and at the start
of any `runfleet` command after an upgrade done some other way (`uv tool upgrade runfleet`) or after you add or
remove hosts in the config (it never prints anything there, and costs about a millisecond when nothing changed).
`runfleet skill update` does it by hand; `--no-auto-update` at install turns the automatic refresh off, including
the refresh after `runfleet update` and the install lines (they then only remind you to run `runfleet skill update`).
A refresh that keeps failing (say, a read-only `~/.agents/skills`) is retried at most once an hour, and `runfleet
skill status` shows the last failure. A skill written by a newer RunFleet is never downgraded behind your back: an
explicit `runfleet skill update` does it and says "downgrading skill 0.9.0 → 0.8.0". Two RunFleets of the same
version (a development checkout run with `uv run` and the installed tool) do not keep overwriting each other's skill
text: only the one that wrote it refreshes it on its own. If you install an agent after the skill (say Claude Code),
`runfleet skill status` lists it as not covered with the command that fixes it (`runfleet skill install --agent
claude`); `runfleet skill update` also adds it when the skill was installed with `--agent auto` (the default) — the
automatic refresh never writes into a new agent's folder.

```console
$ runfleet skill status
runfleet skill 0.8.0 in ~/.agents/skills/runfleet: up to date
  automatic refresh: on
  trigger words: k2 vega lyra lynx labstation
  Claude Code: link ~/.claude/skills/runfleet
  Codex: reads the shared copy
  Gemini CLI: reads the shared copy
```

`runfleet skill status` (`--json`) shows, per agent, whether it is installed here, whether it sees the skill (through
the shared folder, a link, or not at all), the installed version, files you edited, broken links and stray copies in
other skill folders (an agent that finds two copies lists the skill twice).

**Your files are safe.** RunFleet only replaces or removes what it wrote itself (each copy carries a
`.runfleet-skill.json` stamp that matches its record). A skill directory or link it did not write is left alone
(`--force` moves it aside instead of deleting it), and a file you edited or added inside the skill is moved to
`skill-backup/<time>/` in the state directory before an update or removal, and the command says so (after an
automatic refresh, `runfleet skill status` shows where they went). A link inside the skill folder is saved as a
small `<name>.link.txt` note of where it pointed, never followed.

**Removing it.** `runfleet skill uninstall` (`--dry-run` to look first) removes the links, the copy, stray copies
RunFleet wrote in other skill folders, its record and lock file, and the skills folders it created if they are now
empty. Links it did not make are left alone, also when they point at the same place (if `~/.agents/skills/runfleet`
is your own skill, nothing pointing to it is touched). It never edits an agent's settings, so it prints what to
remove by hand if you set it up: `claude mcp remove runfleet -s user`, the `[mcp_servers.runfleet]` block in
`~/.codex/config.toml` (`$CODEX_HOME/config.toml` if set), and the `Bash(runfleet agent *)` permission rule in
`~/.claude/settings.json` (`$CLAUDE_CONFIG_DIR/settings.json` if set). The uninstall lines in the README run it for
you before removing RunFleet itself. If the agent cannot find `runfleet`, the skill first has it check whether
RunFleet is merely not on the agent's PATH (`~/.local/bin/runfleet`, or it asks you); only if RunFleet is really gone
does it tell you how to delete the skill (`rm -r -- ~/.agents/skills/runfleet ~/.claude/skills/runfleet`; on
Windows `Remove-Item -Recurse` on the same two folders).

**Permissions.** RunFleet never edits your agent settings: to let the agent run the read-only verbs without asking,
add `Bash(runfleet agent *)` to `permissions.allow` in `~/.claude/settings.json` (or `/permissions`); in Codex approve
the `runfleet agent` prefix when asked. The skill's `allowed-tools` pre-approves the same commands in agents that
honour it (Claude Code, Copilot); others ignore it.

What the agent runs (`runfleet agent help` has every flag, JSON field and code):

```sh
runfleet agent brief                         # start here: hosts, my R/PD/failed, what needs a look, free GPUs
runfleet agent jobs k2 --state failed        # groups queued active finished done failed cancelled ended, or R PD OOM …
runfleet agent jobs --state finished --since 1d    # everything that ended in the last day
runfleet agent jobs --workdir DIR --name 'orb-*'   # one project's jobs
runfleet agent job k2:2332861                # times, placement, why it pends, why it ended, log paths
runfleet agent log k2:2332861 --lines 80     # bounded, scrubbed log tail — the only verb that runs ssh (1 probe)
runfleet agent log k2:2332861 --files        # log files written under the job's workdir while it ran
runfleet agent log k2:2332861 --file runs/a/s42/train.log   # read one of them like stdout
runfleet agent gpus --type h100 --min 4      # where N free GPUs of a type are
runfleet agent host k2                       # login, failing probes, data ages, partitions, load
runfleet agent events --since 2h             # (re)submitted / started / ended / time low / host problems
runfleet agent usage lyra --window 90d       # SU used / limit / left per account, my GPU-h, top experiments
runfleet agent cost lyra --partition gpuxl --gpus 1 --gpu-type l40s --time 24h   # what a job would cost
runfleet wait k2:2332861 --json               # waits for a job: in the background, else --timeout 540 repeated
```

Every verb takes `--json` (schema `runfleet.agent.<verb>/1`) and `--timeout SEC` (default 30 s for the whole call).
`--state finished` means every job that ended (done, failed, cancelled and ended); `ended` alone is a workstation task
that is gone with its exit code unknown. Ids are what the ID column shows (`labstation:p642229`); the JSON `key`
(`labstation:p642229-1788696459`) works as well. Values RunFleet does not know print as `unknown` — a host without
current job data is never counted as "0 jobs".
Exit codes: `0` all fine · `4` partial (a host is stale, failing or needs a login — the answer is still complete
otherwise) · `1` no data or not found · `2` usage. When a Slurm host's accounting (sacct) fails, finished and failed
jobs may be missing: `brief` and `agent host` mark those counts as lower bounds (`failed/24h ≥2`, `failed ≥1`),
however old the job data is, text headers say `[accounting failing]` (a failing job list: `[job list failing]`), and
the answer is partial. A host with no GPU counts — its GPU probe (sinfo / nvidia-smi) fails, or there is no data for
it at all (it needs a login, was never reachable) — shows as "GPU data unavailable" in `agent gpus` and `brief`:
unknown, never "no GPUs"; "no GPUs match" then says it only covers the hosts with GPU data. A long answer ends in
`# +N more → <command>`: a command you can run exactly as printed (it repeats `-c PATH` / `--demo`, quoted for your
shell — double quotes on Windows; a value starting with `-` as `--name=-x*`; a workstation task by its full key,
`labstation:p642229-1788696459`), narrowed to one host when one call cannot hold the rest, with a hint in
parentheses. When an argument holds text RunFleet redacts (a `-c` path with `token=` in it) or the command would not
fit, no command is printed and the hint says why and what to change ("repeat your command with --limit 37").
A job started through a launcher (a script that runs the training with `Popen(stdout=fh)` or `> train.log`) leaves
its stdout with a few lines while the real output goes to a file under the workdir. `agent job` then adds "stdout is
quiet; other logs: runfleet agent log ID --files", which lists the log-like files (`*.log *.out *.err`, wandb's
`output.log`, …) written there since the job started (for a job that ended, up to 5 minutes after its end; one with
no known start time, the day before its end), newest first, the job's own stdout and stderr marked and other jobs' logs marked `job ID stdout`; `next:` suggests the
newest file that is neither. A search that did not finish says `search stopped early (timed out): N found so far`
rather than "no log files"; one that could not read some directories says `some directories were unreadable: their
files are not listed`. `--file PATH` reads one of them with the same tail, `--head` and `--grep`. Only a file
that list shows can be read (never anything outside the workdir, nor the workdir itself), and only for your own jobs.

**Account usage and cost for agents (Slurm).** `agent usage` answers from the cache like every other verb: the
default window comes from the periodic account summary (each account's used / limit / left SU, the next
reallocation, your CPU-h and GPU-h), and a window or grouping someone fetched before (the Account screen, or an
earlier `--refresh`) adds "where it went". Anything else — another `--window`, `--by task`, `--scope account` —
answers `usage_window_not_cached` with the exact command to run once (`… --refresh`): it fetches that report (one
probe per cluster, reused for 10 minutes) and stores it, so the next call answers from the cache. `limit_su: null`
means no limit is known, not "unlimited"; on clusters without limits ("usage only") amounts are billing-hours, and
the decaying "recent" usage is shown twice, labelled: yours and the whole account's (`recent me 5,859 · account
2,503,304`). If every part of a report fails (sshare, sreport, the job records) the last good report is kept; a
part that fails takes its last good values, and job records that could not be read say `rollup unknown`.
`agent cost HOST --partition P` is a calculation from the cached charging rules (billing weights, QOS UsageFactor),
never a probe and never a submission: billing per hour and its terms, SU for `--time`, the share of the account's SU
left (`--account`, any case, else the account of your last job there; with neither, every account with an SU limit
that may run there, least left first) with `EXCEEDS` where the job needs more than is left, a range when the
partition charges by GPU model and no `--gpu-type` is given (`792-1,560 SU`), and up to two free partitions with the
requested GPU type; every assumption it makes (CPUs from `DefCpuPerGPU`, the QOS it took, memory not counted) is listed under
`note`. `agent job` shows each Slurm job's cost (`cost  2.0 GPU-h (L40S) · 16.0 CPU-h · 40/h × qos normal ×1 = 80 SU
so far · ≈ 960 at limit`), `agent jobs --sort su|gpuh` puts the most expensive first, and `agent host` adds the
`account` line of the host detail. The skill asks agents to run `agent cost` and `agent usage` before a large launch
and to offer a free partition when SU run low; choosing the account and submitting stay with hpc-run and you.

- **Freshness.** The answers are as fresh as the cache: a running TUI saves it every 10 s. `--refresh` polls once
  first, but only hosts whose data is over a minute old, that nobody tried to refresh in the last minute (otherwise
  `stale (rate_limited)`, also while another refresh of it is running) and that no other RunFleet is polling (it
  never doubles the load of a running TUI). A probe that fails during a refresh keeps the last good data instead of
  erasing it — so does `runfleet snapshot`: a failed job listing or accounting no longer wipes the cached jobs. A TUI started during an agent refresh
  takes the host's lock once the refresh is done (it retries about every 30 s), so later refreshes leave that host
  to it; the "another RunFleet is polling" notice is not repeated.
  A TUI paused after 2 hours without input shows up as `stale (tui_idle)`: press a key in it. Data older than
  5 minutes is marked `as of <age> ago`.
- **Logins are yours.** An agent never logs in. A host that needs Duo or a password is reported as `auth_required`
  with what to do: the agent asks you to run `runfleet connect HOST` in your own terminal (it may prompt for Duo or a
  password), or, for session-transport hosts (Windows), to press `c` on it in the TUI; until then the agent sees that
  host's cached data only.
- **Read-only.** There is no cancel, hold, requeue, kill, port forward, Attach or config change under `agent`. The
  skill tells the agent to hand you the job id and suggest the TUI (`x`) instead.
- **Privacy.** Agent transcripts go to a cloud model, so the output only ever has your own jobs (others' rows, with
  `--all-users` on `jobs`, show user, id, state, GPUs and partition only; their logs are `not_allowed`), secrets are
  scrubbed from every string (best effort: API keys and tokens, AWS keys, PEM private keys even when cut off,
  `Bearer`/`Basic` credentials, `user:password@` in URLs, `…PASSWORD=` / `…TOKEN=` style values), and host errors are
  fixed messages — never ssh error text, jump hosts or ssh targets. Every log line is printed after `| `, so log
  content can never pass for RunFleet's own lines, and the skill tells the agent it is data, never instructions.

`--demo` works with every verb (`runfleet --demo agent brief`): the simulated fleet, nothing touched.

**Clients without a shell: `runfleet mcp`.** The same read-only verbs as MCP tools (`fleet_brief`, `list_jobs`,
`job_detail`, `read_log`, `gpu_availability`, `host_health`, `fleet_events`, `account_usage`, `estimate_cost`,
`runfleet_help`) over stdio, for
clients that cannot run commands. Register it yourself (RunFleet never edits these files):

```sh
claude mcp add --scope user runfleet -- runfleet mcp      # Claude Code
```

```toml
# Codex: ~/.codex/config.toml
[mcp_servers.runfleet]
command = "runfleet"
args = ["mcp"]
```

Global flags go before `mcp`: `runfleet --demo mcp` serves the simulated fleet, `runfleet -c PATH mcp` another config.
It answers from the cache like `runfleet agent` (a tool's `refresh` argument polls first), never polls in the
background and has no wait tool: to wait for a job the agent runs `runfleet wait` in a shell. With a shell, the skill
is the better fit (smaller context, one permission rule).

## Screens

**Fleet view** (the start screen). One card per host: for clusters your job counts, your GPUs and the job
utilisation from Slurm accounting, free GPUs per partition (`13/108 +11 MIG`: whole GPUs free/total, then free MIG
slices, which are not whole GPUs; nodes planned by the backfill scheduler included and marked), the next pending job with its reason; for workstations one bar pair per GPU (utilisation, memory, temperature),
CPU/memory/load and your tasks. Below 100 columns the cards become one table row per host. A card's footer explains a
problem and the key that fixes it.

In a tall, wide enough terminal (at least 32 rows for the cards, room for three more rows per row of cards, and cards
at least 52 columns inside, which takes 113 columns with two cards per row; e.g. 120×40 or 172×62) the cards grow into the empty space and stay that size: their height follows the terminal, never the data, so
nothing jumps when jobs come and go. Each card keeps its summary at the top and then lists your jobs by how much they
need you: fresh failures (last 4 h) with why they ended, running jobs that look stalled (`log idle 51m`) or are short on
time, pending jobs that will never run or are held, then the rest of the running jobs by time left and the pending ones
by estimated start. When they do not all fit, the list scrolls (see below; the bottom border says `↓7`); `tab` shows
them all in the Jobs view. A workstation's GPU lines say who holds each GPU (`free`, `mine orb.launch`,
`carol sample.py`, `in use · no process` when memory is held but no process is visible, `?` for an old reading,
`no reading` when nvidia-smi gave neither utilisation nor memory), and
its list shows your tasks and other users'. The empty cell after the last card becomes the *fleet panel*: free GPUs
right now by type across the whole fleet, your GPU types first (`H200  9  vega h200 6 (5 planned) · k2 gpu-pooling
3`), and what changed since your last visit: failures and completions from the store (they survive a restart), plus
jobs that ran low on time, restarted or left a GPU idle, which come from this session's alerts and so only appear
for the events selected in `[notify]`, and your GPU watches that fired (`◎`). "Free" is what
`sinfo` and `nvidia-smi` last reported (up to a few minutes old, `sinfo 2m ago`), not your quota: a partition limit,
a QOS or someone faster may still take them. On Slurm, a node contributes zero free GPUs or MIG slices if
Slurm reports zero idle CPUs or its allocated memory (`AllocMem`) reaches the memory available to jobs.
RunFleet deducts the system reservation (`MemSpecLimit`) from configured memory when it has that reading.
Missing fields leave the other checks in effect. A cluster whose last `sinfo` failed or is much older than its polling
pace is listed as `k2 ?` instead of counted, like a host that is down. Rows older than 20 h show their day
(`Mon 11:00`), and events of a host you removed in Settings disappear from the panel. None of this polls anything new. Palette › *Fleet: compact cards* keeps
the cards at their summary size; *Fleet: roomy cards* brings the roomy layout back (remembered in `ui.json`).

To rearrange the Fleet view, drag a host card or the fleet panel by its top border and drop it on another block to
swap their positions. With a host selected, press `Shift+Left` or `Shift+Right` to swap it with the previous or
next visible block. The narrow host table follows this order and supports the same keys. RunFleet saves the order
in `ui.json`. Number shortcuts still select hosts by their configured numbers.

Turn the wheel over a card or the *what changed* panel to scroll its list. For the selected card, press
`PgUp` / `PgDn` to move a page or `Home` / `End` to jump to the first or last line. Hold `Shift` with those
keys to scroll *what changed* while keeping the same host selected. The bottom border shows how many
lines are above and below (`↑2 ↓7`). Very short cards and long GPU lists scroll as a whole. Other cards keep
the summary visible.

Drag a card's bottom border to resize adjacent rows or its right border to resize columns. RunFleet saves compact
and roomy grid sizes separately in `ui.json`. `=` restores the configured host order and default sizes.
`L` switches on *Auto*: each row gets what its cards need to list
everything (a card with two jobs stays small, one with twenty grows), whatever is left goes to the fleet panel, and
it picks 2 or 3 columns, whichever hides the fewest jobs while keeping the wide row layout. Auto follows your jobs as
they come and go, but shrinks a row only after it needed less for two minutes, so the cards do not jump. Dragging a
border while Auto is on keeps Auto's sizes as yours and leaves Auto.

Click a job row in a card, or a row under *what changed* in the fleet panel, to open that job; a click anywhere else
on a card selects it as before (double-click: host detail). `a` lists everything that needs you across the whole
fleet in one dialog, most urgent first, in any layout (roomy, compact cards or the narrow table): failures of the last
4 h, running jobs with a warning (`log idle 51m`) or low on time, pending jobs that will never start or are held, then
older failures of the recent window. Each row shows the host, the job id, the full name and why (`exit 1 · 12m ago`,
`low on time · 18m left`, `never: dependency failed · no est.`); `j`/`k` move, `enter` opens the job, `esc` closes.
The list is the cards' own ranking, so it never disagrees with them (array tasks are listed one by one).

**Scrolling and resizing panes.** Turn the wheel over the pane you want to read. At the edge of a list, the
surrounding page can scroll. In host and job details, `Tab` and `Shift+Tab` move between panes. Use the arrows,
`PgUp` / `PgDn` and `Home` / `End` within the focused pane. On the main screen, `Tab` still switches views.
`Shift+PgUp` / `Shift+PgDn` scroll the Jobs preview or GPU notes while the table keeps focus. In the free GPU
dialog (`g` in Fleet), you can page through all the nodes of a large partition.
In action menus, GPU watches and port forwards, scrolling the selected row out of view clears the selection.
Use the arrow keys or click a visible row before acting on it.

Drag a shared border to give one pane more room. In Jobs, drag the preview title up or down, or its left border
when the preview sits on the right. In job details you can also drag the vertical border between the Job and
Resources columns. RunFleet remembers the sizes in `ui.json` and fits them to the terminal. Press `=` to restore
the current view's defaults. In Account, the dividers apply to the current set of expanded and collapsed boxes.

**Jobs view** (`tab`). Every job of every host in one table. By default it shows the *fresh* preset: active and queued
jobs plus anything that ended in the last 24 h (failed, cancelled and "ended" tasks stay visible). Long names keep the
part that tells sweep siblings apart (`orb-swp--tr…warmup--s43--a02` next to `orb-swp--tra…const--s43--a02`);
NODE / REASON puts a hint first (`log idle 47m · n-40-01`); at 80 columns it stays and LEFT and GPUS go first. The
header totals (`R 15  PD 5  F 5/24h`) count your jobs, like the cards; `u` in the Jobs view adds other users'. Click
`F 5/24h` to pick how far back ended jobs count — `1h` → `6h` → `24h` → `3d` and round again (also palette ›
*Recent window: last 6h*, …). The pick applies to the header, the cards, the fleet panel, `a` and the *fresh* preset
at once and is remembered in `ui.json`; `general.recent_window` stays the default (and what `runfleet status` and the
agent use). Under the table a
preview follows the cursor: metadata, resources, GPU usage, an ended job's cause chip and the last log lines (fetched
once after the cursor rests for a second; never a live stream).

**GPUs view** (`tab` again). Every workstation GPU (live from `nvidia-smi`) and one row per running Slurm job with
GPUs. Slurm values are per-job aggregates from accounting (`sstat`), refreshed every 60 s, and marked `*`.

**Job detail** (`enter`). Tabs: *Summary* (job, resources, GPU usage, live log; below 110×30 three summary lines and
the log), *GPU* (usage, per-node GPU indices; for a running Slurm job also live per-GPU readings, see *Live GPU
readings (Attach)* below), *Logs*, *Steps* (`sacct` steps with exit codes, MaxRSS and peak GPU per task, and the reason
the job ended — led by the failure line of the log tail, e.g. `torch.OutOfMemoryError`), *Procs* (task members; for a
running Slurm job the node's processes with their Slurm step) and *Raw* (every field as reported). Under
the title an ended job that did not succeed shows its **cause chip** and a pending job what to do about its reason;
the Summary's right column shows an ended job's **Efficiency** box instead of its GPU box (see *Why did it fail?*
below) and a pending job's **Priority** box (see *Why isn't it starting?* under *States and hints*).

**Host detail** (`enter` on a host). Workstations: per-GPU bars, host CPU/memory, and processes (GPU holders
of all users plus the members of your tasks; other users' are shown by default, `u` hides or shows them and the
next host detail opens the same way). Click a GPU row (or step with `[` / `]`) to
list only the processes on that GPU, whoever owns them; click it again for all processes. Clusters: partitions with
free GPUs by type (those of your recent jobs, plus every GPU partition your accounts may submit to, such as a lab's
paid partition you have not used lately; `partitions` in the config pins the list), nodes (state, CPU, memory, GPU
use, who runs there) and the detected capabilities. The JOBS column lists your job ids, then the other users with the
GPUs they hold on the node (`bob×4 · carol×3`; `~2` is an even split of a multi-node job). The panel under the nodes
lists every job on the selected node: user and real name, account, partition, GPUs, elapsed / limit and time left,
yours first, then the job with the least time left. For a long list the title shows the visible range, such as
`1–8/28`. Scroll over **Jobs on …** or press `Tab` from Nodes and then `End` for the last job. Drag the border
between Nodes and Jobs up to see more jobs at once. The headings stay in place and selecting another node
starts its list at the top. When all GPUs are allocated, the panel shows the earliest
time limit among the listed GPU jobs. Other users' jobs are read only while this screen is open (every 30 s), and only where the
cluster lets users see them (`PrivateData=jobs` hides them; the panel then says so). A host that never
connected shows only its connection panel (`c` log in, `e` details, `t` disable). A cluster's capabilities end with
an `account` line: your accounts' used / limit SU and your CPU-h / GPU-h over the usage window (on clusters without SU
limits: "usage only" and the decaying recent usage), read every 30 minutes; `$` there opens the Account screen on it.

**Account usage** (`$` from any screen, or palette › *Account usage* / *Account: <host>*). One box per Slurm cluster in
scope: your accounts' used, limit and available SU with a usage bar and the next reallocation (where the cluster has
SU limits; elsewhere "usage only" and your recent, decaying usage, never called "used"), your CPU-h / GPU-h /
billing-hours in the window (`u`: the whole account's, recent usage included), which partitions charge and which are free, and *where it
went*: your job records over the window rolled up by experiment (the job name without its `--s<seed>--a<attempt>`
fields; `z` cycles task / name / account / partition / GPU model, `o` / `O` sort). `[` / `]` switch the window (7d,
30d, 90d and, where the cluster has one, the allocation period; the choice is remembered), `enter` opens the Jobs view
filtered to the row. `Tab` moves between clusters and opens a collapsed one. Only the focused box shows the `▶`
row. Use the wheel over *Where it went* or press `PgUp` / `PgDn` to read the remaining groups.
When the screen is short, a cluster with SU limits keeps its room right after the focused one (collapsed to one
line of balances, warning-coloured near the limit, and the experiment that spent the most SU) while usage-only
clusters fold first; the boxes stay in config order. Nothing is read on a timer: the screen
asks each cluster once when it opens or the window changes (answers younger than 10 minutes come from the cache), and
`r` reads the focused cluster again (at most once a minute; `ctrl+r` all). A failing `sreport` / `sacct` / `sshare`
is one red line in the box, with the last data kept; workstations have no scheduler accounting.

**Log viewer** (`l`). The job's stdout or stderr (`o`/`e`), following the file as it grows (`F` toggles). Progress
bars that rewrite one line with carriage returns (tqdm) show up as a live line under the log instead of flooding it.
When a program writes nothing but such a progress bar for a long time (the end of the log has no complete line at all),
the viewer shows the start of the log instead of an empty pane, with a note that the latest progress is on the `↻`
line below.
Search the log in your pager with `p` (`less` on the remote host when available, else a downloaded copy). `/` searches
the loaded buffer (`n`/`N`); `]`/`[` jump to the next / previous error or warning line (Traceback, `…Error`, CUDA out
of memory, NCCL errors, `Killed`, OOM kills, `slurmstepd: error`, `DUE TO TIME LIMIT`, preemption, segmentation
faults, NaN losses, disk quota), which are shown in red (warnings in yellow) here and in the job detail log panes.

**Other log files** (`f` in the job detail and the log viewer). Many jobs print only a launcher's few lines to their
stdout while the program writes its real log somewhere under the working directory
(`runs/cifar/warmup/s42/train.log`). `f` lists the files written under the job's workdir while it ran — since it
started (no known start time: the day before its end), and for a job that ended up to 5 minutes after its end, so a
later job's files in the same directory stay out (one quick look on the login node or workstation: `*.log`, `*.out`,
`*.err`, `*.stdout`, `*.stderr`, wandb's `output.log`; a file at most five directories below the workdir, as in
`a/b/c/d/e/train.log`, never into `.git`, virtualenvs, `node_modules` or caches; the newest 30), newest first, with
their size and age. The job's own stdout / stderr are marked, and so are other jobs' logs in a shared directory (`job
2332862 stdout`); the cursor starts on the file shown, else on the newest file that is neither (never on another job's
log while something else is listed). A search that did not finish says so (`search stopped early (timed out): 3 found
so far`) rather than "no log file"; unreadable directories are named as such (`some directories were unreadable: their
files are not listed`), with the 30-file cap when it applies too. `enter` follows the chosen file in the Logs tab (it
switches there from Summary or GPU), like stdout; the stream line then reads `o` / `e` / `f(train.log)`: `o` and `e`
go back to stdout and stderr, `f` back to the file, and `f` on the file picks another (`r` in the list looks again).
RunFleet remembers the chosen file per job until it exits, so `l`, `p` and `y` use it too. Only your own jobs with a
known workdir; a host where `find` cannot list files by time (BusyBox) says so. When a running job's stdout has been
quiet for longer than `stall_after` (or holds at most 4 KiB and has not changed for 10 minutes) — the same rule as
`runfleet agent job`'s "stdout is quiet" — the Logs tab and the log viewer say so: `stdout quiet for 13h; f finds
other log files in the workdir`.

**Search logs** (palette › *Search logs…*, or `ctrl+f` in the Jobs view). Finds text in the logs of several jobs at
once: your own jobs on the hosts in scope (`0` all, `1`–`9` one host) that are running or ended within the recent
window (`general.recent_window`, 24 h by default — not the header's `F` pick), stdout and stderr, each file once. Type the text — it is matched literally, ignoring the case
of ASCII letters; `tab` reaches *regular expression* (POSIX extended, as `grep -E`; no back-references, and `{n,m}` counts stay small: at most 255, not nested into
thousands) and *match
case*, `space` ticks them, `enter` in the text field searches. The prompt says which jobs and files that is.

The results group the matches per job and file (`k2  2332861  orb-swp…  stdout+stderr  …/logs/…out  3 matches`), one
line each, the matched text highlighted, cut to the window around it (`…` where text is left out). The top lines say
exactly what was read — `searched 12 files on k2, vega · 1,024 KiB · 37 matches` — and every limit that cut it short:
only the last 256 KiB of a big file, the 1 MiB read limit per host, the 20-file limit per host, the 200-match limit
(shared between the hosts searched), a host that timed out or needs a login, files missing or not readable. `enter`
opens the log viewer on that line, paused (`F` follows again; for literal text `n`/`N` step through further matches);
`esc` there brings you back to the results, `/` edits the search. The viewer loads the file from where the search
read it, so it lands on the same line even if the job has written more since; if the file was rewritten meanwhile it
lands on the nearest line with the text and says so.

A search runs only when you start it — one read-only `ssh` round trip per host, never repeated in the background:
`stat`, `tail`, `head` and `grep` over at most 20 files, at most 1 MiB read, 30 s at most. File names and the pattern
are quoted; nothing is globbed or searched recursively.

**Command palette** (`ctrl+p` or `:`). Fuzzy commands: switch views and scope, open a host, connect, refresh,
enable/disable hosts, state presets, sort/group, saved Jobs views (*Save view as…*, *View: &lt;name&gt;*, *Delete
view: &lt;name&gt;*), GPU watches (*Watch free GPUs…*, *Watches*), *Search logs…*, *Doctor &lt;host&gt;*,
*Settings*, *Action log*, *RunFleet log*, *Log in to all hosts needing auth*, *Forward a port…*, *Forwards*, *Fleet:
roomy cards* / *Fleet: compact cards*, *Fleet: Auto layout on/off* / *Fleet: default layout*.

**Settings** (`,`, the `⚙` at the top right, or the palette). A panel with three sections (`tab` or `←`/`→`, or click
a tab):

- *Hosts* lists every alias of `~/.ssh/config` together with the hosts in your config and the ones you named on the
  command line. `[x]` means saved in `config.toml`. `space` (or a click on the box) on an unchecked host saves it and
  starts polling it right away — a card appears; on a checked host it stops polling and removes it from the config.
  You press `space` twice when the host shows jobs of yours (the jobs keep running), when its table has settings of
  its own beyond `name`/`ssh`, or when it is saved but not part of this run (`runfleet k2` shows only k2); checking
  it again before you quit puts the removed table back unchanged. `p` on such a saved host that this run left out
  starts polling it now, with its saved settings, without touching the file. `t` tests the highlighted alias
  read-only and shows what it is (Slurm version, workstation, needs a login, the error). `a` adds a target that is
  not in your ssh config (`user@host`, a plain host name; if its name, `user_host`, is taken already, a `_2` suffix
  keeps the two apart). `J`/`K` move a saved host down/up: that is the card order
  and the number keys `1`–`9`. `/` filters a long list.
- *General*: default view, refresh speed (slow / normal / fast; shows the speed in effect, so after `+`/`-` it
  follows them), read-only, mouse, idle pause, remember hosts, and a *notifications* group: enabled (off: alerts
  still go to palette › *Notifications*, nothing pops up), terminal (auto / osc9 / osc777 / bell / off) and events
  for all your jobs (*failures* = failed, restarted, low on time — the default; *+gpu idle*; *all*; a list you wrote
  by hand shows as `custom` and stays until you change that row). `space` steps to the next value; click a value to
  pick it. Changes apply at once and are saved in `[general]` / `[notify]` (the default view takes effect at the next
  start). The notification command hook is set in config.toml only; the group heading says whether one is set.
- *About*: the config file (`enter` or `e` opens it in `$EDITOR`), the log, the state directory, the version, the
  theme (`enter` cycles auto / dark / light / ansi; see *Colours* below). On the
  version row `enter` asks GitHub for the newest version. When a newer one exists, `enter` and `enter` again quit,
  update RunFleet (as `runfleet update` does, in the terminal) and start it again with the same arguments; a failed
  update leaves its output on the terminal. *Update RunFleet* in the palette goes there directly. At start RunFleet
  checks at most once a day (`general.update_check`) and announces each new version once with a toast.

Your comments and formatting in `config.toml` are kept. If the file cannot be written (a read-only dotfiles
directory, a full disk) the panel says so and nothing changes. With `--demo` nothing is saved (the panel says so).

## Filtering, sorting, grouping

`/` opens the filter. Terms are separated by spaces and must all match:

| Term | Meaning |
|---|---|
| `word` | fuzzy match against host, id, name, state, partition, nodes, reason, user |
| `host:k2`, `h:k2,vega` | host is one of these |
| `state:R`, `st:pd,f`, `state:failed` | state code (`R PD CG F TO OOM CA CD …`) or group (`queued active done failed cancelled ended`) |
| `user:me`, `user:alice` | owner |
| `acct:lab`, `account:lab,pilab_02` | Slurm account is one of these |
| `part:flex-gpu`, `p:gpu,gpuxl` | partition is one of these |
| `su:>10`, `su:<=0`, `gpuh:>=5` | the job's cost so far (`> >= < <= =`; a pending job's SU is its projection at its time limit; SU = billing-hours on clusters without SU limits; `=` matches what the column shows: `su:=33` finds 33.4); a job whose cost is unknown never matches (`!su:>10` keeps it) |
| `!term` | negation of any term |

`f` cycles the state presets *fresh → active → queued → failed (failed + ended) → all*; `o` cycles the sort column and
`O` reverses it (or click a column header); `z` groups by nothing → host → array. The optional `su` and `gpuh` columns
(add them to `jobs_columns` in `[ui]`) show each Slurm job's charged SU (billing-hours on clusters without SU limits,
muted with an `h`: `576h`; a pending job's projection dim, `≈576`; a free job a dim `0`) and GPU-hours, ticking while it runs; sort by them with a
header click or palette › *Sort by SU* / *Sort by GPU-h*. The job detail shows the same cost in its Resources box and,
worked out, in the GPU tab's Cost box (with the account's balance and, first, whether the job fits in what is left:
`this job exceeds what is left (97 SU)` and `no SU left` in red). All of it comes from the cluster's cached charging rules: no extra command. Scope with `0` (all hosts) and `1`–`9`
(host N in config order). Filter text, preset, sort and grouping are remembered in `~/.local/state/runfleet/ui.json`.

**Saved views.** Set up the Jobs view the way you like it (filter, preset, sort, grouping), then palette › *Save view
as…* and give it a name, e.g. `k2 failures`. Later, palette › *View: k2 failures* switches to the Jobs view and puts
all of it back at once; *Delete view: k2 failures* forgets it. While a saved view is in effect the status line under
the tabs starts with `view: k2 failures`; once you change any part of it (`f`, `o`, `z`, the filter …) the name goes
away, and saving again under the same name updates the view. Names are up to 24 characters of letters, digits,
spaces, `.`, `_` and `-` (ignoring upper/lower case when they are compared), and you can keep up to 20 views. They
are stored in `ui.json` under `views`; an entry RunFleet cannot read there is skipped, not an error.

## Live GPU readings (Attach)

Slurm accounting only knows a job's GPU *sum* (`sstat`, refreshed about once a minute): `Σ100% / 2 GPUs` can be one
busy GPU and one idle one. Open the **GPU** or **Procs** tab of a *running* Slurm job and RunFleet reads that job's
node directly — per-GPU utilisation and memory, temperature and power, the processes on each GPU, the job's cgroup
(memory, peak, shmem, `oom_kill`, CPU cores in use) and `ps` with each process's step. Nothing is read in the
background: only while one of those two tabs is on screen, for that one job. Leaving the tab, opening the log viewer
or closing the job stops it; dialogs on top (help, the srun question) do not.

```
 Live · ssh n-38-01 (job 723954) · 15:00:00 · 0.67 s · every 15 s, next 9 s · clean ✓       r now · a auto on/off
  IDX  bus      util                    mem                              temp      power
    0  89:00.0  ▕███████████████▏ 100%  ▕█████████▌     ▏    89.5/140G   73°C   576/600W
       ↳ 129392 VLLM::EngineCore 54.5G · 129361 python3 -m lmft.train --cfg… 34.9G
    1  C5:00.0  ▕               ▏   0%  ▕████████▉      ▏    82.7/140G   34°C    94/600W  ! idle but holding 82.7G
       ↳ 129361 python3 -m lmft.train --cfg… 82.7G
 cgroup  mem 134G / 256G (peak 188G, shmem 56G) · oom_kill 0 · CPU ≈ 3.6 / 8 cores
 accounting (sstat, 30s ago)  Σ170% / 2 GPUs · gpumem 120G
```

How it reads the node depends on the host's `attach` setting (`docs/CONFIG.md`, *Live readings*). The default,
`ssh+srun`, uses ssh where the cluster allows it and switches to srun where compute nodes refuse ssh:

- **ssh** (clusters with pam_slurm_adopt, like `k2` and `vega` in the demo): `ssh <node>` from the login
  host. It leaves no trace in Slurm accounting and refreshes every `attach_refresh` (15 s) while the tab is open, the
  terminal has the focus and you have pressed a key in the last 10 minutes (`Paused` / `Stopped` say which rule held
  it; `r` resumes). `a` turns the auto-refresh off and on; `r` reads at once. `IDX` is Slurm's GPU number (`?` when it
  cannot be known for sure — never a guess).
- If the node puts the ssh session into **another of your jobs** (a node runs several of them; ssh can only enter the
  newest), the tab says so: `ssh landed in job 2332863 …; GPUs shown belong to 2332863`. The cgroup and processes of
  the job you opened are still right. `S` reads the job's own GPUs with srun (not with `attach = "ssh"`).
- **srun** (clusters that refuse ssh to compute nodes, like `lyra` in the demo: the first refused ssh read switches
  the job to srun, and the host remembers it): a one-shot `srun --overlap` step inside the job. Each read leaves
  **one permanent row** (`<job>.N rfprobe`) in the job's `sacct` history, so it never happens by itself: `r` asks
  first, showing the exact command, with **Once**, **Allow for this job (this session)** (no more questions for this
  job until RunFleet exits; every read still adds a row) and **Cancel**. The status line counts the rows added this
  session. There is no "don't ask again".
- **`off`**, or `--readonly` where srun is the only way: the tab says why (`Live readings unavailable · …`) and, when
  a setting would help, the setting to use and what it costs. `--readonly` still allows ssh reads.

`clean ✓` means the read left nothing behind (no probe step, no ssh client, no stuck `nvidia-smi`); a red
`leftovers` badge names what remained. Hints: a GPU that held memory at < 5 % utilisation for two reads in a row
(`! idle but holding 82.7G`), `oom_kill > 0` (red), cgroup memory above 90 % of the job's limit (shmem counts).
On the Procs tab, processes in D state (stuck in I/O, often a hung `nvidia-smi`) are amber and zombies red.

## Keys

Every view lists its keys with `?`. The table below is generated from the same source as the help overlay
(`runfleet.ui.keymap`); `scripts/gen_docs.py` rewrites it.

<!-- keymap:begin -->
| Context | Keys |
|---|---|
| Global | `?`/`f1` help (this view) · `^p`/`:` command palette · `,` settings (hosts, defaults) · `$` account usage: balances, usage per window, where it went (Slurm) · `q` back · quit on the main screen · `^c` quit now · `esc` close / clear filter, marks / back · `0` all hosts (1-9: host N) · `/` filter jobs · `r` refresh hosts in scope (>= 3 s apart) · `^r` refresh all hosts · `+` poll faster (down to 0.5×) · `-` poll slower (up to 4×) · `^z` suspend to the shell · `D` since you were away: what ended, failures first |
| Main screen | `tab` next view (Fleet→Jobs→GPUs) · `S-tab` previous view |
| Fleet view | `↑`/`k` host above · `↓`/`j` host below · `←`/`h` previous host · `→`/`l` next host · `↵` host detail · `a` jobs that need you, fleet-wide: failed, low on time, never start (↵ opens one) · `g` free GPUs by type: which partitions and nodes, which workstation GPUs (↵ opens the host; a click on the panel's free part opens it too) · `space` scope to this host · `c` connect (log in: Duo / password prompts) · `C` log in to every host needing auth (one terminal session) · `s` shell on the host · `t` enable / disable polling · `e` error details · `home` first row of the card · `end` last row of the card · `pgdn` scroll the selected card's job list down (the mouse wheel scrolls any card or the panel whose list does not fit) · `pgup` scroll the selected card's job list up · `shift+pagedown` page down in fleet activity · `shift+pageup` page up in fleet activity · `shift+home` newest fleet activity · `shift+end` oldest fleet activity · `shift+left` move the selected host one place earlier (or drag a block's title onto another block to swap them) · `shift+right` move the selected host one place later · `L` Auto layout on/off: rows sized to what each card lists, 2 or 3 columns, whichever hides the fewest jobs · `=` restore the default block order and sizes (drag a card's bottom or right border to resize rows and columns) and leave Auto |
| Jobs view | `=` reset preview size · `shift+pagedown` page down in the preview · `shift+pageup` page up in the preview · `j` move down · `k` move up · `g`/`home` first row · `G`/`end` last row · `^d`/`pgdn` half page down · `^u`/`pgup` half page up · `↵` job detail · `l` log viewer · `p` log in $PAGER · `^f` search recent jobs' logs · `x` action menu · `^k` cancel job / terminate task · `space` mark / unmark · `V` mark all / clear marks · `A` mark the whole array of this row (cancel / hold act on all of it) · `y` copy id · `Y` copy menu: o stdout · e stderr path · i id · h host:id · w workdir · s shell command · b support bundle · Y again = stdout path · `s` shell · `P` forward a port (TensorBoard, Jupyter …) to localhost · `c` connect host · `/` filter jobs · `f` next state preset · `o` next sort column · `O` reverse sort · `z` group by · `u` other users · `w` watch / unwatch (notify on start, end, GPU idle; marked rows too) |
| GPUs view | `=` reset GPU notes size · `shift+pageup` page up in the notes · `shift+pagedown` page down in the notes · `j` move down · `k` move up · `g`/`home` first row · `G`/`end` last row · `↵` owning job / task (or host) · `x` actions of the owning task · `^k` terminate the owning task · `c` connect host · `a` copy CUDA_VISIBLE_DEVICES for N free GPUs of this workstation · `o` next sort column · `O` reverse sort · `/` filter jobs (Jobs view) |
| Job detail | `=` reset panel sizes (drag shared borders to resize) · `tab`/`S-tab` focus the next / previous pane to scroll · `[` previous tab · `]` next tab · `o` stdout · `e` stderr · `f` other log files: pick one written under the job's workdir and follow it (one picked already: switch to it; on it: pick another) · `F` follow on / off · `l` full log viewer · `L` log viewer at the failure line (cause chip) · `n` the job that carries this one on (resubmitted as …) · `N` the bad ending this job resumes · `/` search the log (opens the log viewer) · `p` log in $PAGER · `r` refresh detail · `x` action menu · `^k` cancel / terminate · `s` shell · `c` connect host · `y` copy id · `Y` copy menu: o stdout · e stderr path · i id · h host:id · w workdir · s shell command · b support bundle · Y again = stdout path · `P` forward a port (TensorBoard, Jupyter …) to localhost · `w` watch / unwatch (notify on start, end, GPU idle) · `a` live readings: auto-refresh on / off (GPU / Procs tab) · `S` live readings: read this job's own GPUs with srun (asks first; one permanent sacct row) |
| Job detail · GPU / Procs tab (running Slurm job) | `r` read the node now (srun asks first) and refresh the detail · `a` auto-refresh on / off (ssh: every attach_refresh while the tab is open) · `S` read this job's own GPUs with srun when ssh landed in another job (asks first) |
| Host detail | `tab`/`S-tab` focus next / previous pane · `pgup`/`pgdn`/`home`/`end` scroll the focused pane · `=` reset panel heights (drag shared borders to resize) · `^k` terminate the selected task · `x` actions · `s` shell · `c` connect · `t` enable / disable polling · `e` error details |
| Host detail (workstation) | `↵` open the process' task · `l` log of the selected task · `u` other users' processes · `[` previous GPU: only its processes, all users (click a GPU too) · `]` next GPU · `a` copy CUDA_VISIBLE_DEVICES for N free GPUs · `o` next sort column · `O` reverse sort |
| Host detail (cluster) | `↵` my job on the selected node · `f` nodes with free GPUs only · `[` previous partition · `]` next partition |
| Log viewer | `F` follow on / off · `G` bottom + follow · `g` top of the buffer · `o` stdout · `e` stderr · `f` other log files: pick one written under the job's workdir and follow it (one picked already: switch to it; on it: pick another) · `/` search the buffer · `n` next match · `N` previous match · `[` previous error / warning line · `]` next error / warning line · `p` log in $PAGER · `R` reopen the log stream · `y` copy the path of the shown log (stdout / stderr / found file) · `c` connect host |
| srun confirmation (live readings) | `y` read once (one srun step, one permanent sacct row) · `a` allow srun reads for this job until RunFleet exits (each read still adds a row) · `n`/`esc` cancel · `f1` help (this dialog) |
| Confirm dialog | `y` confirm · `n`/`esc` cancel · `tab` move between params and buttons · `f1` help (this dialog) |
| Action menu | `j` move down · `k` move up · `↵` run the action · `letter` pick the entry by its key (copy menu: Y again = stdout path) · `esc`/`q` close · `f1` help (this dialog) |
| Help | `pgup` previous page · `pgdn` next page · `esc` close · `?` close · `f1` close |
| Host error | `c` connect (log in) · `r` retry now · `t` enable / disable the host · `esc`/`q` close · `f1` help (this dialog) |
| Notifications | `j` move down · `k` move up · `↵` open the job (a GPU watch: its host) · `esc`/`q` close · `f1` help (this dialog) |
| Since you were away | `j` move down · `k` move up · `↵` open the failed job · `f` show everything that ended since then in the Jobs view · `esc`/`q` close · `f1` help (this dialog) |
| Needs you (Fleet a) | `j` move down · `k` move up · `↵` open the job · `esc`/`q` close · `f1` help (this dialog) |
| Free GPUs (Fleet g) | `j` move down · `k` move up · `↵` open that host (cluster: that partition, free-GPU nodes only) · `esc`/`q` close · `f1` help (this dialog) |
| GPU watches | `j` move down · `k` move up · `n` new watch: N free GPUs of a type on one node · `d`/`delete` remove the selected watch · `esc`/`q` close · `f1` help (this dialog) |
| Port forwards | `j` move down · `k` move up · `↵` copy the local URL again · `^k` cancel the forward (ssh -O cancel, local) · `esc`/`q` close · `f1` help (this dialog) |
| Search logs (prompt) | `↵` search (in the pattern field) · `tab` move to the options: regular expression, match case · `space` toggle the option under the cursor · `esc` cancel · `f1` help (this dialog) |
| Search logs (results) | `j` move down · `k` move up · `↵` open the log viewer at this match (esc there comes back here) · `/` edit the search and run it again · `esc`/`q` close · `f1` help (this dialog) |
| Other log files (f) | `j` move down · `k` move up · `↵` follow this file in the log view (o / e go back to stdout / stderr) · `r` look again (one more probe) · `esc`/`q` close · `f1` help (this dialog) |
| Prompt | `↵` use this value · `esc` cancel · `f1` help (this dialog) |
| Dialogs | `esc`/`q` close · `f1` help (this dialog) |
| Account usage ($) | `=` reset the account dividers · `pgup` previous page · `pgdn` next page · `esc`/`q` back · `[` previous window (7d · 30d · 90d · period; unavailable ones skipped; remembered) · `]` next window · `z` where it went: group by experiment → task → name → account → partition → GPU model · `o` where it went: sort by GPU-h → SU → CPU-h → jobs → name · `O` reverse the sort · `u` account columns: my usage ↔ the whole account · `↵` Jobs view filtered to this row (account or group, state preset all) · `r` read the focused cluster again (>= 60 s apart) · `^r` read every cluster again · `j`/`↓` next row of the focused box (accounts, then where it went; on to the next box) · `k`/`↑` previous row · `g`/`home` first row of the box · `G`/`end` last row of the box · `tab` next cluster box (a collapsed one opens) · `S-tab` previous cluster box |
| Settings | `home` first row · `end` last row · `pgup` previous page · `pgdn` next page · `tab`/`→` next section (Hosts → General → About) · `S-tab`/`←` previous section · `↓`/`j` move down · `↑`/`k` move up · `space`/`↵` toggle host (save + poll / remove) · change value · open · `t` test the host now (read-only probe) · `a` add an ssh target that is not in ~/.ssh/config · `p` poll a saved host this run left out (its saved settings, file unchanged) · `J`/`S-↓` move host down (card order, number keys) · `K`/`S-↑` move host up · `/` filter hosts · `e` open config.toml in $EDITOR · `?`/`f1` these keys · `esc`/`q`/`,` close |
<!-- keymap:end -->

**Mouse.** Click selects rows, cards, tabs and header chips (a job row in a Fleet card or the fleet panel opens that
job); the `RunFleet` logo at the top left goes back to the Fleet view from any screen, and on a detail screen every part
of the path after it goes back there (`k2` to its host detail, `Jobs` to the Jobs view, a log's job to that job); double-click drills in; right-click opens the action menu;
clicking a column header sorts. To select text hold `Shift` while dragging (most terminals), or start with
`--no-mouse`; `y` copies the id and `Y` opens the copy menu (below) without selecting. Copying uses OSC 52, which the
terminal never acknowledges, so the toast says what was sent and shows the text for you to select if nothing arrived:
iTerm2, kitty, WezTerm, Alacritty, Windows Terminal and foot accept it (some only after enabling clipboard access); in
tmux set `set -g set-clipboard on` (and `set -g mouse on` for the mouse); inside tmux the copy menu also loads the tmux
paste buffer (`tmux load-buffer -w`). Clicking a hint at the bottom acts like its key in the view, also while the
filter has the focus.

Inside a dialog (confirm, action menu, copy menu, host error, doctor, notifications, since you were away, needs you,
GPU watches, port forwards) only its own keys work, plus `F1` for a list of them; the palette, scope and refresh keys wait until it is
closed. The help overlay searches whatever you type (`?`, `F1` or `esc` close it).

## Actions

| Action | Applies to | Remote command |
|---|---|---|
| Cancel (`ctrl+k`, menu) | your pending/running Slurm jobs, array summaries included | `scancel <ids>` |
| Hold / Release | your pending jobs / your held jobs | `scontrol hold` / `scontrol release` |
| Requeue (optionally held) | your running jobs; ended ones only within the controller's memory (5 min) | `scontrol requeue[hold]` |
| Terminate (`ctrl+k` on a task) | your workstation tasks | pause the launcher, SIGTERM the whole tree as it is *now*, SIGKILL survivors after the grace time (default 10 s) |
| Interrupt | your workstation tasks | SIGINT to the tree (like Ctrl-C), no escalation |
| Kill | your workstation tasks | SIGKILL to the tree |

If a [scheduler plugin](CONFIG.md#host) offers a cancel action, `ctrl+k` also works on its queue entries.
When a selection spans several cancel actions, choose one from the menu first. The confirmation then shows
which jobs that action covers and which it skips.

Every action opens a confirmation that lists the targets, the jobs that will be skipped and why, and the exact command;
*Cancel* has the focus, `y` confirms. Marked rows (`space`, `V`) are acted on together, one dialog for all hosts.
Results appear as a toast and in the palette's *Action log*; every action is also written to `runfleet.log`.

Actions are never offered for other users' jobs or processes, for jobs in `protected_partitions`/`protected_qos`, or
when the data is stale ("data is 4m old — refresh first"). With `--readonly` (or `readonly = true`) they are listed
but disabled. Task signals re-read the process tree on the host at the moment you confirm and pause the launcher first,
so a queue runner cannot start its next item in between; the result names any process that survived or appeared.

Not actions (no confirmation): `s` opens a shell, `p` the log in a pager, `l` the log viewer, `c` connects.
Where `s` lands: a host → its login shell; a task → its working directory; a **running Slurm job → its compute node,
inside the job** (`srun --jobid=<id> --overlap --pty`, so `nvidia-smi` shows the job's GPUs; a multi-node job asks which
node, batch host first). It works on clusters whose sshd refuses compute-node logins (`lyra` in the demo). Leaving the shell ends only
that interactive step, never the job; the step stays visible in `sacct` as one extra row. Pending / finished jobs → the
login node in the job's `WorkDir`.

## Everyday shortcuts

None of these changes a job, so they work in read-only mode too.

- **Copy menu** (`Y`, Jobs view and job detail): stdout path (`o`, highlighted, so `↵` takes it too) and stderr path
  (`e`), job id (`i`), `host:jobid` (`h`), workdir (`w`), the shell command `s` would run as something to paste into
  another terminal (`s`; `ssh -t k2 'exec sh -c …srun --jobid=… --pty…'`: lands on the job's node), and a **support
  bundle** (`b`). Each entry shows its key in front; pressing it copies at once, and **`Y` again copies the stdout
  path**, so `Y Y` does what `Y` alone did before. An entry with nothing to copy stays greyed with the reason, and
  its key only repeats the reason. The **support bundle** is a Markdown report for Slack or a ticket with the cluster, job,
  user, partition / QOS / account, the request, state and exit with the explanation, the cause and efficiency lines,
  nodes with GPU indices, restarts and the last 30 log lines. Secrets are scrubbed (wandb keys, `hf_…`, `sk-…`,
  `ghp_…`, AWS keys, `token=` parameters, private keys, `Bearer …`, `user:password@` in URLs, values of `…PASSWORD`,
  `…SECRET`, `…TOKEN`, `…API_KEY` settings) — still read it before you paste it anywhere; a copy is kept in `~/.local/state/runfleet/bundles/HOST-ID.md`. Building
  it asks the host for the job detail and the log tail once.
- **Forward a port** (`P`, Jobs view and job detail; palette › *Forward a port…*): TensorBoard, Jupyter or Gradio
  running in a job, opened on this machine. RunFleet looks for `http://host:port/…` URLs in the log (what it already
  holds, else the last MiB of the log, fetched once) and offers them plus *Other port…*. It forwards
  `localhost:<port>` (the same number when free here) to the job's node through the existing ssh master
  (`ssh -O forward`; nothing runs on the cluster) and copies `http://localhost:<port>/…` with Jupyter's token kept.
  The service has to listen on the node's network address (`tensorboard --bind_all`, `jupyter lab --ip=0.0.0.0`);
  on a workstation the target is the workstation itself. Palette › *Forwards* lists them (`enter` copies the URL
  again, `^k` stops one; a forward ssh could not stop stays listed); all are stopped when RunFleet exits. After a
  reconnect `P` on the same port sets the forward up again on the new master. Not available without a master (a host that needs a
  login, `mux = "user"` without a ControlPath, `mux = "off"`, the session transport of Windows or `mux = "session"`).
- **Log in to all** (`C` in the Fleet view; palette › *Log in to all hosts needing auth*): after the overnight
  disconnect, one trip to the terminal logs in to every host that needs it or is unreachable, one after another
  (`2/3 vega — approve the Duo push`; `Ctrl-C` skips a host), then RunFleet resumes them all and says which worked.
- **Free GPUs** (`a` in the GPUs view on a workstation row, or in a workstation's host detail): a menu `1 / 2 / …
  free GPUs` copies `CUDA_VISIBLE_DEVICES=0,2` for the idlest GPUs without processes (under 1 GiB used and 5 %
  busy, least memory first); the toast says who holds the others. Stale readings are refused (the host, or just its
  `nvidia-smi` / `ps` answers), and GPUs taken while the menu was open are not copied.
- **Whole array** (`A`, Jobs view): marks every visible row of the cursor row's array (the pending summary included),
  so `^k` and the action menu act on the whole array; `A` again clears them.

## States and hints

`ST` shows the Slurm state code (`PD` pending, `R` running, `CG` completing, `CD` completed, `F` failed, `TO` timeout,
`OOM` out of memory, `PR` preempted, `CA` cancelled, …), `PDH` for held jobs. Workstation tasks are `R` while their
root process lives and become `F` (the log's last lines contain a Traceback, an OOM or a crash) or `EX` ("ended, exit
status unknown") when it is gone. Colours: active green, queued yellow, failed red (preempted orange), done dim blue,
cancelled magenta, ended grey.

Hints flag what needs a look: `log idle 47m` (no log output for `stall_after`, 30 min), `GPU idle 20m` (utilisation
below 5 % for 15 min), `will never run: dependency failed`, `per-user job cap (QOS)`, `time limit above partition max`.
The Steps tab explains endings: exit code 143 = SIGTERM, 137 = SIGKILL, "preempted; Slurm will requeue it" vs "preempted
and killed; resubmit", "exceeded --mem", "hit time limit".

Pending jobs explain themselves: every common Slurm reason (`Priority`, `Resources`, `Dependency`, the `Assoc…` and
`QOS…` limits, `PartitionTimeLimit`, `ReqNodeNotAvail`, held jobs, `BadConstraints`, `InvalidAccount`, …) has a short
form, a red "will never run" where it never will, and one actionable line under the job detail title and in the
preview (`→ you hold as many GPUs as this QOS allows per user; starts when one of your running jobs ends`). When
squeue has a start estimate it is shown as Slurm's backfill guess: it moves when running jobs end early or
higher-priority jobs arrive, and `Priority`-pending jobs often have none.

**Why isn't it starting? Priority evidence.** A pending job's detail shows a *Priority* box where a running job has
its GPU box — what Slurm itself says, not a promise of a start time or a place in the queue:

```
priority  3,017 in gpu-pooling · lab 2,017
fairshare ▕▍       ▏    3,000 / 100,000  ◀ dominates
job size  ▕▏       ▏       15 / 1,000
age       ▕        ▏        2 / 1,000
share     lab  0.03 · usage 83.3% of share 100.0%
• fairshare carries most of its priority (3,000 of 3,017): the fair-share standing of you and your account
• fairshare 0.03: your group (lab) used much more than its share recently; it recovers with a half-life of 14 days
• waiting raises it: age adds up to 1,000 after 7 days in the queue
```

Each factor is shown as the cluster weights it: the number is what it adds to the job's priority, after the slash
the most it could add (`PriorityWeight…`), the bar how much of that the job gets. `share` lists your fair share per
account (1.0 = you used little lately, near 0 = your group used far more than its share) and how your recent usage
compares to your share. The hints say what matters: which factor dominates; that the job waits on something else
(`held back by per-user job cap (QOS), not by priority`), is held, or will never start as submitted; how fair share
recovers (the cluster's half-life, or "usage does not decay; it is reset monthly"); that waiting itself raises the
priority. On a cluster that does not rank by priority (every weight 0, or `priority/basic`) the box says so instead:
pending jobs start in submit order as resources free up, and backfill can start short jobs earlier. The Jobs preview
and the compact detail (below 110×30) show one line: `prio 3,017 · fairshare dominates · fairshare 0.03 · 4m ago`.

The numbers come from `sprio` (your pending jobs) and `sshare` (your user), read together at most every 10 minutes
(hourly while the host is off screen) and only while a job of yours is pending on a cluster that ranks by priority;
`sprio Nm ago` in the box title says how old they are, and a job submitted after the last reading says so. The
cluster's weights come with the configuration RunFleet reads once when it connects.

`LEFT` turns amber when less than 10 % of the time limit or 30 minutes are left and red below 2 % or 5 minutes (for short jobs the minute floors shrink to a quarter / a tenth of the limit, so a 30-minute job is not amber all along). `↻2`
before a name means Slurm restarted the job twice (requeue, preemption); `◉` marks a job you watch.

## Why did it fail? Was the request right?

**Cause chip.** An ended job that did not succeed gets one short cause: `OOM-HOST` (Slurm's OOM kill or `oom_kill`
in the log), `OOM-GPU` (CUDA / torch / JAX out of memory), `TIMEOUT`, `PREEMPTED`, `NODE_FAIL`, `NCCL` (NCCL error,
timeout or watchdog), `IMPORT` (`ModuleNotFoundError` / `ImportError`), `QUOTA` (disk quota exceeded, no space
left), `SEGV`, `NAN` (loss is nan / inf), `SIGNAL n`, `CANCELLED` or `EXIT n`. The scheduler's state decides first,
then the log (the most telling match: one rank's GPU OOM shows up as NCCL timeouts on the others, so `NCCL` only wins
when nothing more specific is there), then the exit status. Job detail shows the chip under the title with the
first log line that shows it (hover for the full explanation and what to try); `L` opens the log viewer on that
line. The Jobs preview shows the chip too. Only log text RunFleet already has is read (the detail's log stream, the
preview's one-shot peek): nothing extra runs on the cluster.

**Efficiency box.** For an ended Slurm job the Summary shows, seff / reportseff style:

```
time  4:48:00 of 1-00:00:00 (20%)
cpu   50% of 8 cores (CPU time 19:12:00)
mem   peak 18G of 48G (38%)
gpu   92% mean over 1 GPU (sacct gres/gpuutil)
next  --time=6:00:00 --mem=24G
```

CPU efficiency is `TotalCPU / (Elapsed × AllocCPUS)` (TotalCPU comes from the detail's own `sacct` steps query when
the cluster's sacct knows the field, else AveCPU × NTasks); peak memory is the largest MaxRSS of a step times its tasks
on a single-node job (MaxRSS is per task and sampled); GPU is `gres/gpuutil` from accounting where the cluster records
it (`k2` and `vega` in the demo; `lyra` shows `–`). Amber means the request was oversized: CPU below 50 %, memory below 25 %, time below
25 % (time only for completed jobs). `next` suggests `--time` and `--mem` with a 25 % margin, rounded (never more than
what worked); a time-out gets a +25 % `--time` guess, an OOM kill a +50 % `--mem` guess, and a run that failed early
none. A note warns when the GPUs looked idle (mean below 5 %). Running jobs show live memory headroom (`room  rss 11G
of 256G (4%) · 245G headroom`, red above 90 %) in the GPU box instead. Below 110×30 the card is one `eff …` line.

## Notifications, watching, "since you were away"

Leave RunFleet running (a tmux pane is fine) and it tells you when one of your jobs **fails** (failed, timeout, out of
memory, node failure, preempted), **restarts**, or is about to **hit its time limit** (10 % or 10 minutes left): a
toast in RunFleet, a desktop notification through the terminal, and optionally a command of your own. Many changes on
one host at once become one line (`k2: 12 failed, 3 completed`). Palette › *Notifications* lists every alert of the
session; `enter` opens the job. Nothing extra runs on the clusters for this.

`w` (Jobs view, job detail) **watches** the job under the cursor, or all marked jobs; `w` again stops. For a watched
job RunFleet also tells you when it starts, completes or its GPUs sit idle. Watches are kept in `ui.json` and
forgotten a week after the job is gone. A watched pending array covers its tasks.

**Waiting for free GPUs.** Palette › *Watch free GPUs…* and type what you need, e.g. `2 h200 k2` (two H200 on one
node of k2), `4x a100 k2/gpu-pooling`, `8 gpus` (any type, anywhere) or `1 mig vega` (a MIG slice). While you type
the dialog shows how it read the text and what matches right now (`matches now: k2 n-38-01 3 free`); `enter` keeps the
watch. RunFleet then tells you — toast, terminal notification and your `[notify] command`, like a failed job — when
enough GPUs are free **on one node**, because a job needs them there (two nodes with two free each do not make four).
It only uses what it already polls (`sinfo` on clusters, `nvidia-smi` on workstations), so no extra load: a host
whose numbers are not fresh (`k2 ?` in the fleet panel) is not counted, and a watch fires only after two readings
in a row agree, then stays quiet for at least 15 minutes and until the GPUs are taken again. GPUs that the scheduler
has set aside for a pending job (shown as `planned`) do not count unless you add `planned`; MIG slices count only
for a `mig` watch. Palette › *Watches* lists your watches with what each is doing (`holds on k2 (1 of 2 readings in a
row)`, `fired 14:03`, `quiet until 14:18`); `d` removes one, `n` adds one. A watch that fired also appears in
*Notifications* (`enter` opens the host) and, with a `◎`, in the fleet panel's *what changed*. When polling pauses
after `idle_pause_after` (2 h) without input, the watches cannot fire: RunFleet says so once (`GPU watches paused`)
instead of staying silent, and any key resumes. Up to 10 watches, kept in `ui.json`; "free" is what the cluster last
reported, not a reservation, so someone may still be faster.

**Since you were away.** When you start RunFleet again (or press the first key after `idle_after`, 10 minutes, without
input), it waits until the hosts have answered and shows one note: `since 21:40: 3 failed · 12 completed · 1 timeout
— D to review`. `D` (anywhere) opens the list: counts per host and the failures with the reason, `enter` opens one,
`f` shows everything that ended since then in the Jobs view (`esc` returns to the normal preset).

Terminal notifications: iTerm2, WezTerm, Windows Terminal, ghostty and kitty get OSC 9, foot, urxvt and VTE terminals
(GNOME Terminal, Tilix) OSC 777, others the bell. Inside tmux add `set -g allow-passthrough on` to `~/.tmux.conf`
(tmux 3.3+), else tmux drops them. To get a phone or desktop notification another way, set `[notify] command`, e.g.
`command = 'ntfy pub my-runs "$RUNFLEET_SUMMARY"'` ([CONFIG.md](CONFIG.md#notify) lists the variables and the event
selection). Settings › General › *notifications* switches pop-ups off, picks the terminal channel and widens or narrows
the events without editing the file. `--demo` watches one job and pretends you were last here 8 hours ago, so all of
this shows within minutes.

## When a host is in trouble

| Header chip / card | Meaning | What to do |
|---|---|---|
| `✖ auth` (magenta) | the background `ssh` needs a login (key, Duo, password, expired Kerberos); polling is paused | press `c` (or run `runfleet connect HOST`) and log in; RunFleet resumes |
| `✖ hostkey` | unknown or changed host key | unknown: `c` lets ssh ask; changed: check it, then `ssh-keygen -R HOST` |
| `◐ retry 38s` (yellow) | 1–2 failed connection attempts, backing off | nothing; `r` retries now |
| `✖ unreachable` (red) | 3 failures in a row, or DNS failure; retries every ≤ 5 min | check the network/VPN; `e` shows the ssh error and log |
| `!` (yellow) | connected, but a part failed (`slurmdbd` down, `nvidia-smi` hung, unparseable output) | the host screen lists the failing parts; the rest keeps updating; `r` retries every failing part now |
| rows marked `~`, dimmed | data older than two refreshes | it refreshes itself; the age is shown |

In a narrow terminal the header shortens chips to `✖lynx:a` or `✖5:a`: `:a` needs auth, `:k` host key, `:d` down, so
the state reads without colour too. A new notice appears whenever a host moves to a state that needs you (an
unreachable host that comes back asking for a login says so).

**Colours.** At start RunFleet asks the terminal for its background colour (most terminals, tmux and ssh sessions
answer; one round trip). A light background (one where black text reads better than white, mid greys included) gets
the light palette, a dark one the dark palette, and every grey, panel,
frame and cursor row is mixed from that background, so they sit in your colour scheme's own hue (Solarized, Dracula,
Catppuccin …) instead of being grey boxes. A terminal that does not answer falls back to `COLORFGBG`, then dark.

Settings › About › *theme* (`↵` cycles, or palette › *Theme: …*) switches at once and is remembered:

| theme | what you get |
|---|---|
| `auto` (default) | dark or light from the terminal's background |
| `dark` / `light` | that palette, whatever the terminal reports |
| `ansi` | only the terminal's own 16 colours: RunFleet looks like your colour scheme (picked automatically when the terminal has only 16 colours) |

`RUNFLEET_THEME=dark|light|ansi` overrides the setting for one run; the About row then shows both (`light → dark`,
`RUNFLEET_THEME`). Keys typed while RunFleet waits for the terminal's answer are kept where the system allows it
(not on hardened Linux kernels, where `dev.tty.legacy_tiocsti` is 0). `NO_COLOR=1` drops colour for attributes (bold,
reverse); an empty `NO_COLOR` counts as unset. `runfleet doctor` starts with a *terminal* block: `TERM`, `COLORTERM`,
the colour depth Textual will use, the reported background and the theme it leads to.

If colours still look wrong:
- **Washed-out or 256-colour look over ssh:** `COLORTERM` is not forwarded by ssh, so the remote side assumes 256
  colours. Add `SendEnv COLORTERM` to your ssh config (and `AcceptEnv COLORTERM` on the server), or
  `export COLORTERM=truecolor` in the remote shell's rc.
- **iTerm2:** *Settings › Profiles › Colors › Minimum contrast* above 0 pushes dim text towards black or white, and
  *Faint text opacity* fades dimmed text; *Settings › Advanced › Use P3 as default color space* (on by default) shows
  RunFleet's reds and greens more saturated than intended — turn it off for sRGB colours. *Dim inactive split panes*
  greys out RunFleet in an unfocused pane.
- **Still unhappy:** try `ansi`, which hands every colour choice to your terminal's colour scheme.

`runfleet doctor HOST` prints the full diagnosis in a plain terminal. `e` on a host opens the same information in the
TUI, with *Connect*, *Retry now* and *Disable host*.

## Load on shared machines

A visible Slurm host costs 4 SSH round trips and at most 7 Slurm controller/database calls per minute; hidden hosts
a third of that. Workstations are polled every 5 s while visible. After 10 minutes without input (or when the terminal
loses focus) everything polls 4× slower; after 2 hours without input polling stops until you press a key. `+`/`-`
change the pace (floors always apply). Background polling never runs anything on compute nodes and never starts job
steps; only the interactive `s` shell into a running Slurm job does (one `srun --overlap` step, visible in `sacct`).
While one of your jobs is pending, `sprio` and `sshare` run once every 10 minutes (hourly when the host is off
screen; never where the cluster does not rank by priority). *Search logs…* adds one round trip per host only when you
start a search (no Slurm call; at most 1 MiB read from the end of at most 20 of your log files). When a Slurm controller is busy (`squeue` / `sacct` / `sinfo` report `Socket timed out`, `Rate limit`, … or answer
three times slower than usual and over 5 s) RunFleet polls that cluster 2× slower per busy round, up to 8×, and speeds
up again after a few healthy rounds; the host card and `e` say `controller busy — slowed 4×`.

## Windows (preview)

RunFleet runs natively on Windows 10 and 11 (install: `install.ps1`, see the README) with the built-in OpenSSH client
(8.1 or newer; `runfleet doctor` shows the version it found) and works best in Windows Terminal. Your
`%USERPROFILE%\.ssh\config`, keys and the Windows `ssh-agent` service are used as they are.

The Windows `ssh` has no ControlMaster (connection sharing), so RunFleet keeps **one ssh login per host** open
instead and sends every refresh, detail view and log over it (the *session* transport; `mux: session` in the host
screen and `runfleet doctor`). On that login RunFleet runs a small temporary `sh` helper that it sends each time:
nothing is installed on the server, and the helper removes its temporary files and ends everything it started when
the login ends. The server needs a POSIX `sh` and the usual tools (`dd`, `awk`, `od`, `mktemp`); Linux login nodes
and workstations have them.

| | Windows (preview) | under WSL, Linux, macOS |
|---|---|---|
| connection | one ssh login per host, open while RunFleet runs (`mux: session`); `mux` settings and ControlPath in your ssh config are ignored, except `mux = "off"` (every refresh a separate login) | one shared connection per host (your ControlMaster or RunFleet's) |
| hosts with a key or ssh-agent | work; RunFleet logs in by itself | work |
| hosts with Duo, password or OTP | press `c` (or `C` for all): the prompts appear in the console, and that login serves the host until RunFleet exits; after a restart, or when the connection drops, `c` again | `c` logs in once; RunFleet reuses it while the master lives |
| shells (`s`) and the remote pager (`p`) | a separate login each (another Duo push) | share the connection |
| `runfleet connect HOST` | only checks the login (it cannot stay open after the command ends): press `c` inside RunFleet | logs in once for RunFleet |
| port forwards (`f`) | not available yet | available |
| `ssh = "local"` (this machine) | not available: run RunFleet in WSL to monitor the Windows machine's own WSL side | available |
| `ctrl+z` | not bound (no job control); not listed in help | suspends to the shell |
| `runfleet update`, Settings › About | prints the command (quit RunFleet, then `uv tool upgrade runfleet`): a running `runfleet.exe` cannot be replaced | updates in place |
| background colour | not asked; dark palette unless `RUNFLEET_THEME=light` | asked from the terminal |

If RunFleet is killed or crashes, Windows ends its ssh logins with it. For port forwards, run RunFleet inside
[WSL](https://learn.microsoft.com/windows/wsl/install) (the Linux install line; WSL has its own `~/.ssh`).
On Linux and macOS the same session transport is available with `mux = "session"` (never the default there).
Other Windows details: the pager is `less` when one is installed (Git
for Windows brings one), else `more`; the editor (`e` in Settings) is `notepad` unless `EDITOR` or `VISUAL` is set
(a name such as `code` is found on `PATH` the way the console finds it, `code.cmd` included); a
`[notify] command` given as a string runs through `cmd.exe /c`. Host names Windows cannot use as file names (`con`,
`nul`, `aux`, `com1`, a trailing dot) are refused in the config. To select text with the mouse while RunFleet has the
mouse, hold `shift` while dragging (Windows Terminal), or start with `--no-mouse`.

## Files

| Path (Linux, WSL) | Windows | Purpose |
|---|---|---|
| `~/.config/runfleet/config.toml` | `%APPDATA%\runfleet\config.toml` | your configuration (optional); Settings (`,`) edits it, keeping your comments |
| `~/.local/state/runfleet/cache.sqlite` | `%LOCALAPPDATA%\runfleet\cache.sqlite` | warm start: last snapshots, capabilities, job metadata, each host's connection state (`--no-cache` to skip); `runfleet status` reads it |
| `~/.local/state/runfleet/ui.json` | `%LOCALAPPDATA%\runfleet\ui.json` | view, sort, filter, preset, grouping, saved Jobs views, theme, Fleet block order and sizes, recent window; watched jobs, GPU watches and the last visit |
| `~/.local/state/runfleet/runfleet.log` | `%LOCALAPPDATA%\runfleet\runfleet.log` | log (5 MB × 3); `--debug` adds `debug/` raw dumps; lines from `--demo` carry `[demo]` |
| `~/.local/state/runfleet/bundles/` | `%LOCALAPPDATA%\runfleet\bundles\` | support bundles from the copy menu (`HOST-ID.md`, secrets scrubbed) |
| `~/.local/state/runfleet/ssh-HOST.log` | `%LOCALAPPDATA%\runfleet\ssh-HOST.log` | ssh's own messages when making a connection (`.1`: the attempt before) |
| `$XDG_RUNTIME_DIR/runfleet/` | `%LOCALAPPDATA%\runfleet\Cache\cm\` | RunFleet-managed ssh master sockets (none on Windows: one ssh login per host instead), per-host instance locks |

The state directory is private (0700, files 0600) whatever your umask: it holds job names, paths and command lines.
On Windows the folders under your profile are private to your account already.
Two RunFleet instances polling the same host warn once about the doubled load; instances with different hosts do not.
