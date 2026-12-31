# Praxis Agent

**A modular, CLI-first local AI agent for computer and desktop workflows.**

Praxis Agent is a local AI-agent prototype that translates natural-language instructions into computer operations. It uses a locally hosted language model, an LLM-based toolkit router, a LangGraph execution loop, and an external approval gate to coordinate tool execution.

The project is designed around a programmatic-first approach: operations are performed through command-line tools, scripts, APIs, and supported application interfaces. Desktop applications can also be launched visibly when a task requires them.

**Project status:** Functional prototype under active development. Core architecture and several practical workflows have been implemented and manually tested. Routing reliability, task verification, evidence handling, browser research, persistence, and security hardening remain areas of development.

---

## 1. Core capabilities

Praxis Agent currently provides the following toolkit categories:

- **Browser:** Browser navigation and interaction through Playwright MCP.
- **Gmail:** Read-only inbox search and email retrieval through the Gmail API.
- **Desktop:** Application launching, file opening, media controls, volume, notifications, clipboard, and system information.
- **Shell:** Approval-gated command execution and background-job management.
- **Files:** Read-only file and directory inspection, filename discovery, content search, and log scanning.

The agent can select the relevant toolkit for a task before execution. The LangGraph agent then selects individual tools and coordinates their execution.

## 2. Architecture

### 2.1 System overview

```mermaid
flowchart TD
    U[User] --> CLI[CLI]
    CLI --> R[Toolkit Router]
    R --> REG[Toolkit Registry]
    REG --> G[LangGraph Agent]
    G <--> LLM[Local LLM Server]
    G --> A[Approval Gate]
    A -->|Approved| T[Active Toolkit Tools]
    A -->|Denied or Blocked| G
    T --> B[Browser MCP]
    T --> M[Gmail API]
    T --> D[Desktop Utilities]
    T --> S[Shell and Job Manager]
    T --> F[Files Toolkit]
```

### 2.2 Main components

| Component | Responsibility |
|---|---|
| `agent/cli.py` | Interactive command-line interface and task lifecycle |
| `agent/router.py` | Selects toolkits based on the user's task |
| `agent/graph.py` | Coordinates model calls, tool execution, approvals, and results |
| `agent/approval.py` | Enforces tool execution policies |
| `agent/toolkits/registry.py` | Loads configured toolkits and their tools |
| `agent/mcp_client.py` | Connects to and inspects MCP servers |
| `agent/jobs.py` | Manages shell commands and background jobs |
| `config.py` | Loads model and application configuration |
| `toolkits.json` | Defines enabled toolkits and their execution policies |
| `mcp_servers.json` | Defines external MCP server configuration |

### 2.3 Task execution lifecycle

1. The CLI receives a natural-language task.
2. The approval gate resets temporary approvals from the previous task.
3. The router sends the task and toolkit descriptions to the language model.
4. The router parses the model's response and selects enabled toolkits.
5. The toolkit registry activates the selected toolkits.
6. The graph receives the task and the tools made available by the registry.
7. The model decides whether to respond directly or request tool execution.
8. The approval gate checks the requested tool and its configured policy.
9. Approved tools execute, and their results are returned to the model.
10. The graph continues until the model responds without requesting another tool or reaches the configured execution limit.
11. The CLI displays the response and waits for the next task.

Toolkit selection currently takes place once before graph execution. The agent cannot activate an additional toolkit dynamically during the same task.

### 2.4 Model and conversation state

The project uses an OpenAI-compatible API endpoint to communicate with the local model server.

The graph uses LangGraph's `MessagesState` and `MemorySaver` checkpointing. The CLI uses a fixed thread identifier during its running session. Conversation state is held in memory and is discarded when the process exits.

The current graph configuration includes:

| Setting | Value | Purpose |
|---|---:|---|
| `MAX_TOOL_CHARS` | 8,000 | Maximum characters retained from an individual tool result |
| `KEEP_FULL_TOOL_MSGS` | 2 | Number of recent tool results retained in full |
| Graph recursion limit | 40 | Maximum graph steps per task |

The model input is text-oriented. Non-text tool content is converted to an omission marker rather than being processed as image input.

---

## 3. Toolkit reference

Five toolkit categories are configured in the project.

### 3.1 Browser

**Backend:** External Playwright MCP server
**Transport:** stdio
**Recorded tool inventory:** 25 tools

The browser toolkit provides browser navigation and interaction through Chromium.

Its documented operations include:

- Navigate to URLs and return to previous pages.
- Click, type, and fill form fields.
- Select dropdown options and interact with page elements.
- Manage browser tabs and dialogs.
- Read page content through accessibility-tree snapshots.
- Search page content.
- Inspect browser console messages and network requests.
- Wait for page conditions.
- Capture browser screenshots.

Browser tool definitions and schemas are supplied by the external MCP server rather than a local Python browser implementation.

The configured server command is:

```bash
npx -y @playwright/mcp@latest --browser chromium
```

The exact runtime tool inventory depends on the installed MCP server version and should be verified when that dependency changes.

### 3.2 Gmail

**Module:** `agent/toolkits/gmail.py`
**API:** Gmail API v1
**Access:** Read-only OAuth scope
**Tools:** 2

| Tool | Purpose |
|---|---|
| `gmail_list_emails` | Lists and searches inbox messages |
| `gmail_read_email` | Retrieves an individual email |

Supported search parameters include result count, sender or subject queries, and date boundaries.

The toolkit:

- Restricts searches to `in:inbox`.
- Limits listing requests to 20 messages.
- Uses local-time date boundaries.
- Prefers plain-text message content.
- Strips HTML when plain text is unavailable.
- Limits retrieved message bodies to 6,000 characters.
- Marks returned email content as untrusted data.

The OAuth scope is:

```text
https://www.googleapis.com/auth/gmail.readonly
```

The toolkit does not implement sending, deleting, archiving, labeling, or modifying email.

Authentication uses:

```bash
python -m agent.toolkits.gmail_auth
```

OAuth client credentials and tokens are stored under `secrets/`.

### 3.3 Desktop

**Module:** `agent/toolkits/desktop.py`
**Backend:** Linux desktop utilities
**Tools:** 10

| Tool | Purpose | Backend |
|---|---|---|
| `desktop_open_app` | Launches an installed application | `gtk-launch` |
| `desktop_open_path` | Opens a file, folder, or HTTP(S) URL | `xdg-open` |
| `desktop_media_status` | Reads media playback status | `playerctl` |
| `desktop_media_control` | Controls media playback | `playerctl` |
| `desktop_get_volume` | Reads volume and mute state | `wpctl` |
| `desktop_set_volume` | Sets volume or mute state | `wpctl` |
| `desktop_notify` | Displays a desktop notification | `notify-send` |
| `desktop_clipboard_read` | Reads clipboard text | `wl-paste` |
| `desktop_clipboard_write` | Writes clipboard text | `wl-copy` |
| `desktop_system_info` | Reports system information | `psutil` |

Application discovery checks installed desktop entries, including system, user, Snap, and Flatpak locations.

Ambiguous application names return candidate applications rather than selecting an arbitrary match.

The path-opening tool refuses executable files. It launches the requested target through the desktop environment but does not independently verify the resulting window or rendered content.

The current desktop toolkit provides application launching and system utilities. It does not implement general native-application control.

### 3.4 Shell

**Module:** `agent/toolkits/shell.py`
**Backend:** Bash, subprocess, and `psutil` job management
**Tools:** 7

| Tool | Purpose |
|---|---|
| `run_command` | Executes a short command |
| `job_start` | Starts a background job |
| `job_status` | Reports job status |
| `job_wait` | Waits for job completion or matching output |
| `job_output` | Retrieves job output |
| `log_scan` | Scans job output for errors and warnings |
| `job_stop` | Stops a running job |

Short commands execute through Bash with a configurable timeout. Background jobs retain their metadata and logs under:

```text
~/.praxis/jobs/
```

The `PRAXIS_JOBS_DIR` environment variable can override this location.

Shell execution uses the current user's permissions. Selected environment variables whose names resemble credentials are filtered from the child process environment.

The command restrictions are based on a denylist of selected risky command patterns. This is a best-effort restriction and is not a shell sandbox.

Command execution and background-job creation require individual approval.

### 3.5 Files

**Module:** `agent/toolkits/files.py`
**Access:** Read-only filesystem inspection
**Tools:** 4

| Tool | Purpose |
|---|---|
| `file_read` | Reads text-file contents |
| `file_list` | Lists files and directories |
| `file_search` | Searches file contents |
| `file_scan` | Scans files for error or warning patterns |

The toolkit supports filename discovery, directory inspection, text reading, content searching, and log inspection.

It includes restrictions for sensitive directories and credential-related files, skips common generated directories during scans, refuses binary files, and applies result-size limits.

**Filename discovery and content search are separate operations.**

- `file_list` with a filename pattern is used to discover files by name or extension.
- `file_search` searches the contents of files.

File creation and modification are not implemented in this toolkit. Those operations are handled through the Shell toolkit.

---

## 4. Toolkit registry and configuration

The `toolkits.json` file defines the available toolkit categories.

Each toolkit entry contains:

| Property | Purpose |
|---|---|
| `enabled` | Enables or disables the toolkit |
| `description` | Describes its capabilities to the router |
| `source` | Identifies the Python module or MCP server |
| `read_only` | Lists tools that can execute without approval |
| `blocked` | Lists tools that cannot execute |
| `one_at_a_time` | Requires individual approval without task-wide automatic approval |

The registry loads Python toolkits lazily and establishes MCP connections when required.

The router receives toolkit names and descriptions. Detailed tool definitions are supplied to the agent only for activated toolkits.

---

## 5. Approval and security model

Tool execution is mediated by an approval gate outside the language model.

For actions requiring approval, the CLI displays the tool name and its exact JSON arguments.

### 5.1 Approval choices

| Input | Behavior |
|---|---|
| `y` | Approves the current call only |
| `a` | Approves the same tool automatically for the remainder of the current task |
| `n` | Denies the call and optionally sends a reason to the model |

Tools configured as `one_at_a_time` offer only `y` and `n`. Temporary approvals are cleared when a new task starts.

### 5.2 Policy classes

| Policy | Behavior |
|---|---|
| Read-only | Executes without an approval prompt |
| Ask | Requires approval for the call |
| One at a time | Requires individual approval and does not offer task-wide automatic approval |
| Blocked | Execution is refused |

### 5.3 Implemented safeguards

- Approval decisions are enforced by the agent process rather than delegated to the model.
- Exact tool arguments are displayed before approval.
- Calls outside the task's active toolkit set are rejected.
- Blocked tools cannot execute.
- Denied calls return feedback to the model.
- Tool exceptions are returned as error messages.
- Gmail uses a read-only OAuth scope.
- Filesystem inspection blocks selected sensitive paths and credential files.
- Shell execution filters selected credential-related environment variables.
- Tool outputs are limited in size.
- Email, browser, file, and clipboard content is identified as untrusted data.

### 5.4 Security limitations

The approval gate is a human-in-the-loop control, not a complete isolation mechanism.

Shell commands execute as the current user. The command denylist does not provide comprehensive protection against arbitrary shell syntax or alternative command paths. Shell execution is not sandboxed by the current implementation.

The `a` approval applies to subsequent calls of the same tool during the current task. This includes calls made after the model has read external content.

Browser sessions use a local browser profile. Authenticated sessions in that profile may be accessible through browser tools.

Clipboard reading can expose sensitive copied content and therefore requires individual approval.

The model's instruction to treat external content as data rather than instructions is advisory. Approval prompts and operator review remain important safeguards.

---

## 6. Technology stack

| Technology | Role |
|---|---|
| Python | Main implementation language |
| LangChain | Model integration and tool interfaces |
| LangGraph | Agent execution loop and state management |
| llama.cpp | Local model-serving runtime |
| OpenAI-compatible API | Communication with the model server |
| Playwright MCP | Browser automation |
| Chromium | Browser runtime |
| Gmail API v1 | Read-only email access |
| Bash and subprocess | Shell execution |
| `psutil` | System and process information |
| Linux desktop utilities | Application launching and desktop functions |

The Python dependencies are declared in `requirements.txt`.

External runtime dependencies include Node.js and the Playwright MCP package for browser functionality, as well as the desktop utilities required by the Desktop toolkit.

PostgreSQL and pgvector dependencies are present in the project configuration, but the current graph implementation described in the source audit uses `MemorySaver`, not a PostgreSQL checkpointer.

---

## 7. Installation and setup

### 7.1 Prerequisites

The documented development environment includes:

- Ubuntu desktop environment.
- Python 3.12 with `venv`.
- Docker, for the local model-serving environment.
- A reachable OpenAI-compatible model endpoint.
- Node.js and npm for Playwright MCP.
- Linux desktop utilities for the Desktop toolkit.
- A Google account and OAuth credentials for Gmail functionality.

### 7.2 Python environment

```bash
cd ~/Ai-Agent-project

python3 -m venv .venv
source .venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
```

Verify the primary Python dependencies:

```bash
python -c "import langgraph, langchain_mcp_adapters, mcp; print('imports ok')"
```

### 7.3 Browser dependencies

Install Node.js and Chromium support for Playwright MCP.

The documented Node.js setup uses Node.js 22:

```bash
sudo apt update
sudo apt install -y curl ca-certificates

curl -fsSL https://deb.nodesource.com/setup_22.x | sudo -E bash -
sudo apt install -y nodejs

node --version
npx -y playwright install chromium
```

### 7.4 Desktop utilities

Install the utilities used by the desktop toolkit:

```bash
sudo apt install -y playerctl wl-clipboard
```

Check the required commands:

```bash
for c in gtk-launch xdg-open playerctl wpctl notify-send wl-copy wl-paste; do
    printf "%-12s" "$c"
    command -v "$c" || echo "MISSING"
done
```

### 7.5 Model-server configuration

The documented default model endpoint is:

```text
http://10.19.32.8:8090/v1
```

The default model alias is:

```text
ncdc-chat
```

Configure the environment variables in `.env`:

| Variable | Purpose |
|---|---|
| `LLM_BASE_URL` | OpenAI-compatible model endpoint |
| `LLM_API_KEY` | API authentication key |
| `LLM_MODEL` | Model alias |
| `DATABASE_URL` | Required by the documented settings loader, although not used by the active `MemorySaver` graph |
| `AGENT_API_KEY` | Present in settings; no use was identified in the audited runtime path |

Never commit `.env` or credentials to version control.

Verify model-server connectivity:

```bash
set -a
source .env
set +a

curl -m 10 -s "$LLM_BASE_URL/models" \
    -H "Authorization: Bearer $LLM_API_KEY"
```

A successful response should list the model exposed by the configured server.

### 7.6 Gmail authentication

Create a Google Cloud project, enable the Gmail API, configure OAuth consent, and create a Desktop application OAuth client.

Place the downloaded credentials at:

```text
secrets/credentials.json
```

Set restrictive permissions and authenticate:

```bash
mkdir -p secrets
chmod 600 secrets/credentials.json

python -m agent.toolkits.gmail_auth
```

The OAuth token is stored under `secrets/`. These credentials and tokens must remain excluded from version control.

### 7.7 Browser MCP configuration

The browser MCP server is configured through `mcp_servers.json`.

For visible browser operation, the MCP process may need the environment variables from the active desktop session, including:

- `DISPLAY`
- `WAYLAND_DISPLAY`
- `XDG_RUNTIME_DIR`
- `XAUTHORITY`
- `HOME`
- `PATH`

The MCP configuration is machine- and session-specific and should not be committed as a universal configuration.

The documented server command uses `@playwright/mcp@latest`. Pinning a tested version is recommended for reproducible installations.

---

## 8. Running Praxis Agent

Start the CLI from the project directory:

```bash
cd ~/Ai-Agent-project
sg uinput -c ".venv/bin/python -m agent.cli"
```

The CLI displays the enabled toolkits and waits for a task.

Use:

```text
exit
```

or:

```text
quit
```

to leave the application.

### 8.1 Console output

| Console output | Meaning |
|---|---|
| `router chose: [...]` | Toolkits selected for the task |
| `N tools sent, prompt tokens: M` | Number of tool definitions and prompt-token count |
| `Agent wants to run: ...` | A tool call awaiting approval |
| `auto-approved: ...` | A read-only tool executed without a prompt |
| `Blocked by policy: ...` | A blocked tool call was refused |
| `Agent: ...` | Model response |

### 8.2 Example tasks

| Task | Expected toolkit |
|---|---|
| Arithmetic or general question | None |
| Open a website | Browser |
| Search and summarize inbox messages | Gmail |
| Report CPU, memory, and disk information | Desktop |
| Launch an installed application | Desktop |
| Read a file | Files |
| Find files by extension | Files |
| Create or modify files | Shell |
| Execute a Python program | Shell |
| Start and inspect a background process | Shell |

For tasks involving multiple operations, the router must select all required toolkit categories before the agent loop begins.

---

## 9. Verification and test record

Verification has been performed through source inspection and manual interactive tests. The recorded results are not a substitute for an automated regression suite.

### 9.1 Recorded implementation checks

The earlier project verification record includes successful checks for:

- Local model-server connectivity.
- Structured tool-call generation.
- MCP client discovery of the documented browser tools.
- Visible browser startup when the display environment is configured.
- Approval denial and model adaptation.
- Browser navigation and page-content retrieval.
- Toolkit selection for tasks that do not require tools.
- Gmail OAuth authentication and read-only inbox retrieval.
- Desktop system-information reporting.
- Application launching.
- Clipboard operations and approval behavior.

### 9.2 Manual workflow tests

The subsequent manual test history records successful demonstrations of:

- Creating, renaming, moving, copying, and deleting files and directories.
- Creating nested project structures.
- Writing and executing Python files.
- Compiling Python source files.
- Searching for files by name and extension.
- Copying project directories and verifying identical contents with `diff -r`.
- Opening files through desktop applications.
- Creating a project summary document.
- Refactoring Python code and running tests.
- Diagnosing and correcting a deliberately introduced runtime error.
- Opening a specified Python file in a new Visual Studio Code window.
- Creating a directory and file, then reading the file to verify its exact contents.

### 9.3 Recorded failures and incomplete tests

The manual test history also identifies:

- An exact-phrase content search that returned a false match.
- A recursive filename search that did not complete successfully in one test.
- A project-review workflow with duplicate reads and inconsistent reporting.
- A browser research task where the browser toolkit was selected but actual navigation and extraction were not demonstrated in the retained test record.
- A router parsing failure that activated all enabled toolkits.

These results indicate that successful execution of individual tools does not guarantee accurate task completion.

### 9.4 Testing approach

The project uses manual interactive tests to evaluate actual behavior. A formal automated regression suite and continuous integration workflow are not established in the documented implementation.

Future verification should record:

1. The exact user prompt.
2. The router's selected toolkits.
3. Tool calls and approval decisions.
4. Raw tool results.
5. Independent verification of the resulting state.
6. The final agent response.
7. Any discrepancies between the result and the reported outcome.

---

## 10. Known limitations

### 10.1 Toolkit routing

The router parses model output using a regular expression to locate a JSON-like array. If parsing fails, the current implementation falls back to all enabled toolkits.

This is a reliability and least-privilege weakness. The router also selects toolkits only once per task.

### 10.2 Task completion and verification

The graph does not maintain a structured task checklist or evidence ledger. It relies substantially on model reasoning to determine progress and completion.

There is no deterministic completion verifier. A successful command or process exit does not independently establish that the user's requested result was achieved.

### 10.3 Tool-result handling

Tool results are converted to text. Non-text content is not passed to the model as image input.

Older tool messages are compacted to control context usage. This can reduce the amount of historical evidence available to the model during longer tasks.

### 10.4 Browser research

Browser operations depend on the external Playwright MCP server. Automated-browser detection, unavailable pages, and server-version changes can affect execution.

Selecting the Browser toolkit does not by itself establish that research was completed. Navigation, page extraction, and source evidence must be verified.

### 10.5 Native desktop applications

The Desktop toolkit can launch applications and open paths. It does not provide general control of native application interfaces or independent verification of window contents.

Application-specific programmatic interfaces are the intended direction for more advanced workflows.

### 10.6 Shell security

Shell execution runs with the current user's permissions. The denylist and approval gate are not equivalent to operating-system isolation or sandboxing.

### 10.7 Persistence

The active graph uses in-memory checkpointing. PostgreSQL-related dependencies and configuration exist, but durable PostgreSQL graph persistence is not connected in the audited implementation.

### 10.8 Configuration consistency

The source audit identified several configuration items that require review:

- `DATABASE_URL` is required by the settings loader although the graph uses `MemorySaver`.
- The Files toolkit implements read-only operations, but its policy configuration does not classify those tools as read-only.
- Gmail uses a read-only OAuth scope, while its tools are configured to require approval.
- The Playwright MCP dependency uses an unpinned `@latest` version.
- The Compose configuration contains a static database password and publishes the PostgreSQL port.
- `psutil` appears more than once in the audited requirements file.

These items should be checked against the active repository configuration before deployment.

---

## 11. Development priorities

Development should prioritize reliability and safe execution before expanding the toolkit inventory.

### Priority 1 — Routing and execution reliability

- Replace free-form router parsing with strict output validation.
- Prevent malformed router responses from activating every enabled toolkit.
- Add focused routing tests.
- Improve selection for tasks involving multiple toolkit categories.

### Priority 2 — Evidence and verification

- Improve task progress and result tracking.
- Distinguish attempted operations from verified outcomes.
- Reduce contradictory final reports.
- Establish clear completion and stopping criteria.
- Improve exact-match and filename-search behavior.

### Priority 3 — Security and configuration

- Review Shell execution restrictions and isolation boundaries.
- Review approval-policy consistency across toolkits.
- Remove unused or unsafe database defaults.
- Pin external MCP dependencies.
- Review secret handling and environment configuration.

### Priority 4 — Integration reliability

- Verify browser navigation and content extraction end to end.
- Improve desktop application-opening verification.
- Test Gmail and background-job workflows end to end.
- Add automated regression tests.

### Priority 5 — Persistence and application-specific capabilities

- Decide whether PostgreSQL-backed persistence is required.
- Integrate durable checkpointing only when needed.
- Add application-specific programmatic integrations after the core agent is reliable.

---

## 12. Project structure

The main project components are organized as follows:

```text
Ai-Agent-project/
├── agent/
│   ├── cli.py
│   ├── router.py
│   ├── graph.py
│   ├── approval.py
│   ├── mcp_client.py
│   ├── jobs.py
│   ├── skills/
│   └── toolkits/
│       ├── registry.py
│       ├── gmail.py
│       ├── gmail_auth.py
│       ├── desktop.py
│       ├── shell.py
│       └── files.py
├── db/
│   └── init.sql
├── config.py
├── toolkits.json
├── mcp_servers.json
├── requirements.txt
├── docker-compose.yml
├── .env.example
└── README.md
```

The browser implementation is provided by the external Playwright MCP server rather than a local Python browser module.

Machine-specific configuration, OAuth credentials, tokens, and environment files should not be committed to the repository.

---

## 13. Data handling

| Data | Processing | Storage |
|---|---|---|
| Task text and tool results | Sent to the configured local model endpoint | In-memory graph state during the CLI session |
| Email content | Retrieved through Gmail API and passed to the local model | Not intentionally persisted by the agent |
| Web-page content | Retrieved through the browser toolkit and passed to the local model | Browser profile is stored locally by Chromium |
| OAuth credentials and token | Used for Gmail authentication and token refresh | Local `secrets/` directory |
| Background-job metadata and logs | Managed by the Shell job manager | Local `~/.praxis/jobs/` directory |

The local model endpoint is the configured destination for model requests. Gmail authentication involves Google's OAuth service and Gmail API.

Operators should protect the local browser profile, OAuth files, environment configuration, clipboard contents, and background-job logs.

---

## 14. Glossary

| Term | Definition |
|---|---|
| Agent loop | Repeated cycle of model requests, approvals, tool execution, and observations |
| Approval gate | Component that enforces tool execution policies |
| LangGraph | Framework used to coordinate the agent's stateful execution |
| MCP | Model Context Protocol, used to connect external tool servers |
| Playwright | Browser automation framework |
| Router | Component that selects toolkits for a task |
| Toolkit | A named group of tools with a shared backend and configuration |
| Tool call | A structured request from the model to execute a named tool |
| Untrusted data | External or user-controlled content that must be treated as data rather than executable instructions |

---

## 15. Project status

Praxis Agent has an implemented CLI, local-model integration, toolkit routing, a LangGraph execution loop, an approval gate, and five toolkit categories.

Manual tests demonstrate practical file-management, shell, Python execution, and desktop application-launching workflows. Browser and Gmail integrations are implemented, with recorded verification checks.

The project remains a functional prototype. Its next stage is focused on reliable routing, evidence-based verification, safe execution, consistent configuration, and automated regression coverage.

**The primary development objective is to make existing capabilities dependable before introducing additional architectural layers or expanding the toolkit inventory.**