# Praxis Agent: Setup Guide and Technical Documentation

Praxis Agent is a CLI-first local AI agent that carries out computer tasks from natural-language instructions. A language model served through an OpenAI-compatible endpoint plans the work, a router selects toolkits, a LangGraph loop executes tool calls, and an approval gate controls what may run.

## Contents

1. [Features](#1-features)
2. [Architecture](#2-architecture)
3. [Project structure](#3-project-structure)
4. [Installation and setup](#4-installation-and-setup)
5. [Running Praxis](#5-running-praxis)
6. [Configuration](#6-configuration)
7. [Toolkit reference](#7-toolkit-reference)
8. [Approval and security model](#8-approval-and-security-model)
9. [Code reference](#9-code-reference)
10. [Maintenance guide](#10-maintenance-guide)
11. [Troubleshooting](#11-troubleshooting)
12. [Data handling](#12-data-handling)
13. [Glossary](#13-glossary)

---

## 1. Features

| Area | Capability |
|---|---|
| Input | Multiline instructions can be pasted as a single task |
| Routing | The model selects only the toolkits a task needs; more can be added during the task |
| Planning | Multi-step tasks are tracked in a plan shown to the model on every turn |
| Loop control | Redundant calls are skipped, and runs without progress are ended with a report |
| File changes | Exact-content writing and editing, verified by reading the file back |
| File discovery | Search and listing results use full absolute paths |
| Commands | Short commands and persistent background jobs with log analysis |
| Approval | Human review of actions, with exact multiline previews |
| Reporting | A program-generated record of changes and commands follows each answer |
| Integrations | Browser (Playwright MCP), Gmail (read-only) and Linux desktop utilities |

## 2. Architecture

```mermaid
flowchart TD
    U[User] --> CLI[CLI]
    CLI --> R[Toolkit router]
    R --> REG[Toolkit registry]
    REG --> G[LangGraph agent]
    G <--> LLM[Model server]
    G --> A[Approval gate]
    A -->|Approved| T[Toolkit tools]
    A -->|Denied or blocked| G
    T --> B[Browser MCP]
    T --> M[Gmail API]
    T --> D[Desktop utilities]
    T --> S[Shell and job manager]
    T --> F[Files]
```

### 2.1 Task lifecycle

1. The CLI reads the instruction.
2. Task-wide approvals from the previous task are cleared.
3. The router selects toolkits, and the registry activates them. A toolkit that fails to start is reported and skipped.
4. The model receives the system prompt, the conversation, the current plan, the recorded actions and the available tools.
5. The model either answers or requests tool calls.
6. Each call is checked for availability and repetition, then passed to the approval gate.
7. Results return to the model, and the cycle repeats.
8. The run ends when the model answers without a tool call, or when a loop limit forces a final report.
9. The CLI prints the answer and the record of actions.

### 2.2 Loop control

| Rule | Behaviour |
|---|---|
| Repeated read | Skipped if the earlier result is still visible and nothing has changed since |
| Identical results | A call that keeps returning the same result is skipped (after 2 failures or 3 successes) |
| Polling | `job_status` is limited to 3 consecutive calls and `job_wait` to 10 |
| No progress | A warning after 2 rounds without new information; a final report after 4 |
| Round limit | 40 tool rounds per request |
| Denials | An identical denied call is not asked again; after 2 denials the agent must stop and report |
| Same step | After a denial, later non-passive calls in that step are skipped |

A tool round is one model turn that requests one or more tools.

### 2.3 Context and state

Conversation state is held in memory by LangGraph's `MemorySaver` and is discarded when the process exits. The CLI uses one thread identifier per session.

Each tool result is capped at 8,000 characters, keeping the start and the end. Recent results are kept in full up to a combined 32,000 characters; older ones are shortened. Results the model has not yet seen are always kept in full. Non-text tool content is replaced with an omission marker.

## 3. Project structure

```text
Ai-Agent-project/
├── agent/
│   ├── cli.py              Terminal interface and task lifecycle
│   ├── router.py           Toolkit selection
│   ├── graph.py            Agent loop, planning and loop control
│   ├── approval.py         Input handling and approval gate
│   ├── jobs.py             Commands, background jobs, log scanning
│   ├── mcp_client.py       MCP server configuration and inspection
│   └── toolkits/
│       ├── registry.py     Toolkit loading and MCP sessions
│       ├── shell.py        Command, file-writing and job tools
│       ├── files.py        Read-only file tools
│       ├── desktop.py      Linux desktop tools
│       ├── gmail.py        Read-only Gmail tools
│       └── gmail_auth.py   Gmail OAuth sign-in
├── config.py               Model and application settings
├── toolkits.json           Toolkit definitions and approval policy
├── mcp_servers.json        External MCP server definitions
├── requirements.txt        Python dependencies
├── docker-compose.yml      Container configuration
├── .env.example            Environment template
└── README.md               This document
```

## 4. Installation and setup

### 4.1 Prerequisites

- Ubuntu desktop environment
- Python 3.12 with `venv`
- Docker, for the local model-serving environment (llama.cpp)
- A reachable OpenAI-compatible model endpoint that supports tool calling
- Node.js 22 and npm, for Playwright MCP
- A Google account and OAuth client, for Gmail

### 4.2 Python environment

```bash
cd ~/Ai-Agent-project
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
pip install prompt_toolkit
```

`prompt_toolkit` is required by the CLI. Add it to `requirements.txt` if it is not already listed.

Verify the primary dependencies:

```bash
python -c "import langgraph, langchain_mcp_adapters, mcp, prompt_toolkit; print('imports ok')"
```

### 4.3 Environment variables

Copy `.env.example` to `.env` and set:

| Variable | Purpose |
|---|---|
| `LLM_BASE_URL` | Model endpoint; documented default `http://10.19.32.8:8090/v1` |
| `LLM_API_KEY` | API key for the endpoint |
| `LLM_MODEL` | Model alias; documented default `ncdc-chat` |
| `DATABASE_URL` | Must be set because the settings loader requires it |
| `PRAXIS_JOBS_DIR` | Optional; overrides the job directory `~/.praxis/jobs/` |

Never commit `.env` or credentials to version control.

Check connectivity to the model server:

```bash
set -a; source .env; set +a
curl -m 10 -s "$LLM_BASE_URL/models" -H "Authorization: Bearer $LLM_API_KEY"
```

The response should list the configured model.

### 4.4 Browser support

```bash
sudo apt update
sudo apt install -y curl ca-certificates
curl -fsSL https://deb.nodesource.com/setup_22.x | sudo -E bash -
sudo apt install -y nodejs
node --version
npx -y playwright install chromium
```

The server is defined in `mcp_servers.json` and runs over stdio:

```bash
npx -y @playwright/mcp@latest --browser chromium
```

For a visible browser, the server may need `DISPLAY`, `WAYLAND_DISPLAY`, `XDG_RUNTIME_DIR`, `XAUTHORITY`, `HOME` and `PATH` from the active desktop session. These values are specific to each machine. Pinning a tested package version instead of `@latest` gives reproducible installations.

### 4.5 Desktop utilities

```bash
sudo apt install -y playerctl wl-clipboard
for c in gtk-launch xdg-open playerctl wpctl notify-send wl-copy wl-paste; do
    printf "%-12s" "$c"; command -v "$c" || echo "MISSING"
done
```

### 4.6 Gmail authentication

1. In Google Cloud, create a project, enable the Gmail API, configure OAuth consent and create a Desktop application OAuth client.
2. Save the downloaded file as `secrets/credentials.json`.
3. Restrict its permissions and sign in:

```bash
chmod 600 secrets/credentials.json
python -m agent.toolkits.gmail_auth
```

The token is stored under `secrets/`. Exclude this directory from version control.

## 5. Running Praxis

```bash
cd ~/Ai-Agent-project
sg uinput -c ".venv/bin/python -m agent.cli"
```

### 5.1 Controls

| Input | Effect |
|---|---|
| Enter | Submit the instruction |
| Alt+Enter | Insert a new line |
| Paste | Multiline text stays together (requires a terminal with bracketed paste) |
| Ctrl+C while typing | Clear the current line |
| Ctrl+C during a task | Stop the task; a command already running may continue until it ends or times out |
| Ctrl+D, `exit`, `quit` | Leave Praxis |

### 5.2 Console messages

| Message | Meaning |
|---|---|
| `router chose: [...]` | Toolkits selected for the task |
| `(N tools sent, prompt tokens: M)` | Size of the model request |
| `Plan:` | The agent recorded or updated its plan |
| `Agent wants to run:` | An action is awaiting approval |
| `auto-approved:` | The tool ran without a prompt |
| `Skipped repeated call:` | Loop control prevented a redundant call |
| `Recorded actions` | Program-generated record of changes and commands |

### 5.3 Example instructions

| Instruction | Toolkits |
|---|---|
| General question or arithmetic | None |
| Open a website and read it | Browser |
| Summarise recent inbox messages | Gmail |
| Report CPU, memory and disk use | Desktop |
| Find or read files | Files |
| Open a file in an application | Shell (with Files to locate it) |
| Create a program, test it and verify it | Files and Shell |
| Start a long build and follow its log | Shell |

## 6. Configuration

`toolkits.json` defines the five toolkits.

| Property | Meaning |
|---|---|
| `enabled` | Whether the toolkit is offered |
| `description` | The text the router uses to choose it |
| `source` | `{"type": "python", "module": ...}` or `{"type": "mcp", "server": ...}` |
| `read_only` | Tools that run without approval |
| `blocked` | Tools hidden from the model and refused |
| `one_at_a_time` | Tools approved call by call, with no task-wide option |

Current policy (tools not listed require approval and offer the task-wide option):

| Toolkit | `read_only` | `one_at_a_time` | `blocked` |
|---|---|---|---|
| Browser | `browser_snapshot`, `browser_find`, `browser_console_messages`, `browser_network_requests`, `browser_network_request`, `browser_wait_for`, `browser_take_screenshot` | `browser_evaluate`, `browser_file_upload` | `browser_run_code_unsafe` |
| Gmail | None | None | None |
| Desktop | `desktop_media_status`, `desktop_get_volume`, `desktop_system_info` | `desktop_clipboard_read` | None |
| Shell | `job_status`, `job_wait`, `job_output`, `log_scan` | `run_command`, `job_start`, `file_write`, `file_edit` | None |
| Files | None | None | None |

## 7. Toolkit reference

### 7.1 Shell

| Tool and parameters | Behaviour |
|---|---|
| `run_command(command, cwd="", timeout=60)` | Runs a Bash command; timeout 1 to 300 seconds; reports exit code, working directory and output |
| `file_write(path, content, overwrite=False)` | Creates a file with exact content; replaces only when `overwrite` is true |
| `file_edit(path, old_text, new_text, replace_all=False)` | Replaces exact text in a UTF-8 file; the match must be unique unless `replace_all` is true |
| `job_start(command, cwd="", name="")` | Starts a background job, or returns the identical job already running |
| `job_status(job_id="")` | Reports one job, or lists recent jobs |
| `job_wait(job_id, timeout=60, until="")` | Waits up to 120 seconds for completion or a matching line |
| `job_output(job_id, tail=50, grep="")` | Returns up to the last 400 lines, optionally filtered |
| `log_scan(job_id, pattern="")` | Counts and lists errors, warnings and custom matches |
| `job_stop(job_id)` | Stops the job's whole process group, politely and then forcibly |

Paths for `file_write` and `file_edit`, and any `cwd`, must be absolute (`~` is accepted). The default working directory is the home directory. File writes preserve permissions, replace the file in one step and are verified by reading it back.

Jobs survive agent restarts. Their states are `running`, `finished`, `failed`, `stopped` and `lost`.

### 7.2 Files

| Tool and parameters | Behaviour |
|---|---|
| `file_read(path, start_line=1, num_lines=200)` | Returns up to 400 numbered lines and states where to continue |
| `file_list(path="~", pattern="*", recursive=False, max_entries=100)` | Lists entries with full paths; up to 300 |
| `file_search(directory, text, glob="*", regex=False, max_matches=30)` | Case-insensitive content search; up to 100 matches |
| `file_scan(path, pattern="")` | Summarises errors, warnings and custom matches in a text file |

Use `file_list` to find files by name and `file_search` to search their contents. Paths must be absolute. Recursive operations skip `.git`, `node_modules`, `.venv`, `__pycache__` and `.cache`. Binary files are not read, and `file_search` skips files over 5 MB. Sensitive locations are blocked (see section 8.3).

### 7.3 Browser

The tools and their schemas come from the external Playwright MCP server, so the inventory depends on the installed version. They cover navigation, clicking, typing, form filling, tabs and dialogs, accessibility-tree snapshots, page search, console and network inspection, waiting and screenshots.

### 7.4 Gmail

| Tool | Behaviour |
|---|---|
| `gmail_list_emails` | Lists and searches inbox messages by count, sender or subject, and date |
| `gmail_read_email` | Retrieves one message |

Access uses the `https://www.googleapis.com/auth/gmail.readonly` scope. Searches are limited to the inbox and 20 messages, dates use local time, plain text is preferred over stripped HTML, and message bodies are limited to 6,000 characters.

### 7.5 Desktop

| Tool | Purpose | Backend |
|---|---|---|
| `desktop_open_app` | Launch an installed application | `gtk-launch` |
| `desktop_open_path` | Open a file, folder or web address | `xdg-open` |
| `desktop_media_status` | Read playback status | `playerctl` |
| `desktop_media_control` | Control playback | `playerctl` |
| `desktop_get_volume` | Read volume and mute state | `wpctl` |
| `desktop_set_volume` | Set volume or mute | `wpctl` |
| `desktop_notify` | Show a notification | `notify-send` |
| `desktop_clipboard_read` | Read clipboard text | `wl-paste` |
| `desktop_clipboard_write` | Write clipboard text | `wl-copy` |
| `desktop_system_info` | Report system information | `psutil` |

The agent's instructions direct it to open applications and files through the Shell toolkit (`code`, `xdg-open`, `gtk-launch`) and not through `desktop_open_app` or `desktop_open_path`. This is enforced by instruction, not by policy.

### 7.6 Agent control tools

These are defined in `graph.py` and need no approval because they change nothing on the computer.

| Tool | Purpose |
|---|---|
| `update_plan(steps)` | Records steps with status `pending`, `in_progress`, `done` or `failed` |
| `request_toolkits(names)` | Activates additional enabled toolkits during a task |

## 8. Approval and security model

### 8.1 Approval choices

| Input | Effect |
|---|---|
| `y` | Approve this call |
| `a` | Approve this tool for the rest of the task (not offered for one-at-a-time tools) |
| `n` or Enter | Deny, with an optional reason sent to the model |

Arguments are shown as literal text, multiline values appear line by line, and control characters are made visible. Text typed or pasted before a prompt appears is discarded.

### 8.2 Command restrictions

Commands matching these patterns are refused: privilege escalation; recursive deletion of the root, home or a bare wildcard; filesystem formatting and raw device writes; shutdown and reboot; fork bombs; piping downloads into a shell; and recursive permission changes on `/`.

Environment variables whose names suggest credentials are removed from commands and jobs.

### 8.3 Protected paths

The Files tools, `file_write` and `file_edit` refuse `.ssh`, `.gnupg`, `secrets`, `.aws` and `.kube` directories; files such as `credentials.json`, `token.json`, SSH private keys, `environ`, `shadow` and `.env*`; and `.pem`, `.key`, `.p12`, `.pfx` and `.kdbx` files, including through symbolic links.

### 8.4 Operator responsibilities

- The command restrictions are a safety net, not a sandbox. Commands run with your user permissions and can reach paths that the file tools block. Read each command before approving it.
- Browser tools can use any session signed in to the local browser profile.
- File, web, email and command content is treated as untrusted data by instruction; approval review remains the main safeguard.
- Compare the agent's answer with the recorded actions before relying on it.

## 9. Code reference

### 9.1 `agent/cli.py`

| Function | Responsibility |
|---|---|
| `run_task(task, registry, graph, config)` | Routes the task, activates toolkits and runs the graph |
| `main()` | Creates the gate, registry and graph; runs the input loop; handles interrupts and errors |

### 9.2 `agent/router.py`

| Function | Responsibility |
|---|---|
| `route_toolkits(task, registry)` | Asks the model for a JSON list of toolkits, retrying once if unusable |
| `_arrays(text)` | Extracts every JSON array of strings from the reply |
| `_parse(text, valid)` | Takes the last array, ignores `<think>` blocks and normalises names |

If routing fails, all enabled toolkits except Desktop are selected. `ROUTER_PROMPT` holds the routing rules.

### 9.3 `agent/graph.py`

| Name | Responsibility |
|---|---|
| `AgentState` | Conversation messages and active toolkits |
| `PlanStep`, `update_plan`, `request_toolkits` | Plan schema and control tools |
| `build_graph(registry, gate)` | Builds the graph and sets its recursion limit |
| `active_tools(state)` | Maps tool names to their toolkits |
| `inactive_toolkits(state)` | Lists toolkits that can still be added |
| `agent_node(state)` | Builds the prompt, enforces stop conditions and calls the model |
| `tool_node(state)` | Applies loop control and approval, then executes calls |
| `record(...)` | Stores each result with its outcome and action record |
| `route(state)` | Continues to tools or ends the run |
| `_to_text(out)`, `_clip(text)` | Convert and limit tool output |
| `_signature(name, args)`, `_digest(text)` | Identify repeated calls and results |
| `_outcome(text)` | Classifies a result as success or error |
| `_actions(history)` | Formats the record of actions |
| `_task_start(messages)` | Finds the start of the current task |
| `_calls_of(message)`, `_info(message)` | Read tool calls and result metadata |
| `_history(messages)`, `_progress(messages)` | Track calls, rounds and stalled rounds |
| `_full_results(messages)`, `_compact(messages)` | Manage context and repair unanswered calls |
| `_repeat_reason(name, sig, history, visible)` | Decides whether a call is redundant |

`SYSTEM_PROMPT` defines planning, file, verification, application-launching and security instructions.

### 9.4 `agent/approval.py`

| Name | Responsibility |
|---|---|
| `_newline(event)` | Alt+Enter key binding |
| `ask(prompt)` | Reads input during a task; Ctrl+C or Ctrl+D cancels it |
| `read_input(prompt)` | Clears pending input and reads one, possibly multiline, answer |
| `_visible(text)` | Makes control characters visible |
| `show_args(args)` | Prints the exact arguments |
| `ApprovalGate.__init__` | Initialises task-wide approvals |
| `ApprovalGate.reset_task()` | Clears them for a new task |
| `ApprovalGate.check(name, args, policy)` | Returns whether a call is allowed, and the reason if not |

### 9.5 `agent/toolkits/registry.py`

| Name | Responsibility |
|---|---|
| `Toolkit` and its `policy` property | One toolkit's definition and approval sets |
| `ToolkitRegistry.__init__` | Loads `toolkits.json` and MCP settings |
| `__aenter__`, `__aexit__` | Manage the lifetime of MCP sessions |
| `enabled()`, `catalog()` | List enabled toolkits and describe them to the router |
| `activate(name)` | Loads a toolkit once and warns about unknown names in its policy |
| `_open_session(tk)` | Runs each MCP session in its own task; its inner `own()` opens and closes it |
| `tools_of(name)` | Returns loaded tools, excluding blocked ones |

### 9.6 `agent/toolkits/shell.py`

The tool functions are listed in section 7.1. `get_tools()` returns them to the registry.

| Helper | Responsibility |
|---|---|
| `_fmt_status(st)` | Formats a job's state |
| `_workdir(cwd)` | Requires an absolute working directory |
| `_save(p, content)` | Writes in one step, preserves permissions and verifies |

### 9.7 `agent/toolkits/files.py`

The tool functions are listed in section 7.2. `get_tools()` returns them to the registry.

| Helper | Responsibility |
|---|---|
| `check_path(path)` | Requires an absolute path and blocks sensitive locations |
| `_denied(p)`, `_hidden(p)` | Apply the protection rules, including to link targets |
| `_is_binary(p)` | Detects binary files |

### 9.8 `agent/jobs.py`

| Function | Responsibility |
|---|---|
| `check_command(command)` | Returns why a command is refused, if it is |
| `clean_env()` | Removes credential-like environment variables |
| `truncate(text, limit)` | Keeps the start and end of long text |
| `_regex(pattern)` | Compiles a pattern, falling back to plain text |
| `_cwd(cwd)` | Validates the working directory |
| `_kill_group(pgid, sig)` | Signals a process group |
| `run_command(command, cwd, timeout)` | Runs a command to completion or timeout |
| `_dir(job_id)` | Validates an ID and locates the job folder |
| `_write_meta(d, meta)`, `_read_meta(d)` | Save and load job metadata |
| `_all_metas()` | Lists job metadata, newest first |
| `start(command, cwd, name)` | Starts a job without duplicating a running one |
| `_alive(meta)`, `_group_alive(pgid)` | Check processes, guarding against reused IDs |
| `status(job_id)`, `list_jobs(limit)` | Report job state |
| `_read_lines(path, max_bytes)` | Reads up to the last 20 MB of a log |
| `output(job_id, tail, grep)` | Returns recent or matching lines |
| `wait(job_id, timeout, until)` | Waits, continuing from output already reported |
| `stop(job_id)` | Terminates a job and its children |
| `scan_lines(lines, pattern, max_matches)`, `format_scan(res)` | Analyse and format logs |

## 10. Maintenance guide

### 10.1 Adding a Python tool or toolkit

1. Write the function with the LangChain `@tool` decorator, type hints and a clear docstring; the model reads the docstring.
2. Include it in the module's `get_tools()` list.
3. For a new toolkit, add an entry to `toolkits.json`.
4. Set its approval policy. Put anything that changes data in `one_at_a_time`.
5. In `graph.py`, add read-only tools to `READ_TOOLS` or `PASSIVE_TOOLS` so loop control treats them correctly.

### 10.2 Tuning (`agent/graph.py`)

| Constant | Value | Effect |
|---|---:|---|
| `MAX_TOOL_CHARS` | 8000 | Cap on one result |
| `CONTEXT_TOOL_CHARS` | 32000 | Recent output kept in full; reduce for small context windows |
| `MAX_TOOL_ROUNDS` | 40 | Tool rounds per request |
| `STALL_WARN` / `STALL_LIMIT` | 2 / 4 | Warning and stop thresholds |
| `DENIAL_LIMIT` | 2 | Denials before stopping |

Do not pass `recursion_limit` from the CLI; it would override the value derived from `MAX_TOOL_ROUNDS`.

## 11. Troubleshooting

| Symptom | Check |
|---|---|
| `No module named 'prompt_toolkit'` | Activate `.venv` and run `pip install prompt_toolkit` |
| Model request fails | Verify `.env` and run the `curl` check in section 4.3 |
| `Could not start browser` | Check Node.js, Chromium and `mcp_servers.json` |
| Browser is not visible | Provide the display variables in section 4.4 |
| Gmail fails to authenticate | Run `python -m agent.toolkits.gmail_auth` again |
| "relative path" error | Give the full path, or ask the agent to find the file first |
| Warning about tool names in `toolkits.json` | Correct the misspelled or removed name |
| A paste splits into several tasks | Use a terminal that supports bracketed paste |

## 12. Data handling

| Data | Sent to | Stored |
|---|---|---|
| Instructions and tool results, including file, email and web content | Configured model endpoint | In memory for the session |
| Browser activity | Visited websites | Local browser profile |
| OAuth client and token | Google, for authentication | `secrets/` |
| Job metadata and logs | Read back into the model when requested | `~/.praxis/jobs/` |

## 13. Glossary

| Term | Definition |
|---|---|
| Agent loop | The cycle of model request, approval, execution and result |
| Approval gate | The component that enforces execution policy |
| MCP | Model Context Protocol, for connecting external tool servers |
| Router | The component that selects toolkits |
| Toolkit | A named group of tools with a shared backend and policy |
| Untrusted data | External content treated as information, not instructions |
