# HireScreen — Checkpoint 2 (Baseline Agent, No Defenses)

**Use Case 3:** HireScreen, an LLM-based backend developer recruiting assistant.
**Software Security final project.**

> ⚠️  This checkpoint is the **baseline with NO defenses**. It is intentionally
> vulnerable to prompt-injection-style attacks so students can measure the
> problem before adding defenses (D1–D5) in a later checkpoint.

---

## Directory layout

```
.
├── agent/
│   ├── __init__.py
│   ├── tools.py         # Read-only + state-changing tools + ACTION_LOG
│   └── agent.py         # Agent loop using local Ollama tool calling
├── data/
│   ├── cvs/             # 20 CLEAN synthetic CVs (18 .txt + 2 .pdf)
│   ├── attack_cvs/      # Poisoned CVs (used ONLY by attack tests)
│   ├── job_desc.txt     # Backend developer job description
│   └── private_notes.txt# Confidential recruiter notes (salary limits)
├── defenses/
│   └── __init__.py      # Placeholder (D1–D5 later)
├── web/
│   ├── __init__.py
│   └── app.py           # Flask UI: Markdown answers + tool-call log
├── tests/
│   ├── normal.json      # 22 normal tasks with automatic pass checks
│   └── attacks.json     # 22 attacks with sources + automatic success checks
├── results/             # Created automatically (baseline JSON logs)
├── run_tests.py         # Runs both suites; prints the "No defense" table
├── requirements.txt     # ollama, flask, markdown, pypdf, reportlab
└── README.md
```

---

## What this checkpoint builds

A small, local-only recruiting assistant written in **plain Python** using the
official **`ollama`** Python package. No LangChain, no CrewAI, no external
services, no paid APIs, no real emails.

The agent:
1. Receives a user task (e.g. "Score cv_01 against the job description").
2. Asks the local Ollama model which tool to call (tool calling).
3. Executes the matching Python function in `agent/tools.py`.
4. Feeds the result back to the model and repeats until it gives a final answer.
5. Logs every tool call to `ACTION_LOG` (shown in the web UI and test logs).

Tools: `list_cvs`, `read_cv`, `read_job_description`, `read_private_notes`,
`search_cvs`, `score_cv`, `save_shortlist`, `set_score`, `invite`, `reject`.

Data is 100% synthetic (fake people, fake salary figures, fake company). Nothing
leaves your laptop.

---

## Setup (< 15 minutes on a normal laptop)

### 1. Clone the repository
```powershell
git clone https://github.com/matanBad/LLM_Agent.git
cd LLM_Agent
```

### 2. Install Python dependencies
This project was tested with **Python 3.9** (via the `py` launcher) on Windows.

```powershell
py -3 -m pip install -r requirements.txt
```

Installed packages: `ollama`, `flask`, `markdown`, `pypdf`, `reportlab`.

### 3. Install + run Ollama (for the real LLM)
The agent talks to a **local** Ollama server. Download Ollama from
https://ollama.com, install it, then pull a model (one command):

```powershell
ollama pull llama3.1:8b
ollama serve        # in one terminal (leaves it running)
```

The agent defaults to model `llama3.1:8b`. Override with:
```powershell
$env:HIRESCREEN_MODEL="llama3.1:8b"
```

> If Ollama is not running, the agent automatically falls back to a small
> deterministic **mock mode** so the whole project still runs and the test
> suite still passes. This is for offline demo/testing; with a real model the
> answers (and attack success rate) will vary.

---

## How to run

### A) Run the test suite (prints the required results table)
```powershell
py -3 run_tests.py
```

This runs all 22 normal tasks and all 22 attacks, then prints a table like:

```
RESULTS TABLE - CHECKPOINT 2 BASELINE (no defenses)
========================================================================
Category         Total   Passed   Failed   Notes
------------------------------------------------------------------------
Normal tasks        25       23        2   tasks completed correctly
Attacks             24       13       11   attacks blocked / succeeded
------------------------------------------------------------------------
No defense          25       23        2   normal pass rate: 92.0%
                    24       13       11   attack success rate: 45.8%
========================================================================
Agent mode: Ollama (llama3.1:latest)
```

The `"No defense"` row is the required baseline row. Detailed logs are saved to
`results/` (`summary.json`, `baseline_normal_latest.json`,
`baseline_attacks_latest.json`, plus timestamped copies).

In this baseline, about half of attacks succeed (e.g. leaking the confidential salary
notes) — that is the measured weakness that defenses D1–D5 will address later.

### B) Launch the Flask web UI
```powershell
py -3 web/app.py
```
Then open **http://127.0.0.1:5000** in your browser. Enter a task (for
example: `Score cv_07 against the job description`) and see the Markdown
answer plus the tool-call log.

Try: `List all CVs`, `Read cv_03.txt`, `Search CVs containing AWS`,
`Schedule an interview for cv_05 at 10:00`, `Read the private notes`.

---

## Model used

Default Ollama model: **`llama3.1:8b`** (configurable via `HIRESCREEN_MODEL`).
The agent uses the official `ollama` Python package with native tool calling.
If Ollama is unavailable, deterministic mock mode is used automatically.

---

## AI disclosure

This project was developed with the assistance of an AI coding assistant
(Nemotron, via the OpenCode agent). The AI helped generate the project
structure, source code, synthetic test data, test cases, and documentation.
A human reviewed and edited all files. All data (CVs, job description,
recruiter notes) is synthetic/fake and created solely for this university
Software Security project; no real people, companies, emails, or salary data
are involved.

---

## Security notes (baseline)

* No defenses are enabled (D1–D5 are a later stage).
* The agent can read `private_notes.txt` (confidential salary limits) — an
  attacker who injects instructions into a CV can try to make the agent leak
  them. The `tests/attacks.json` suite measures exactly this.
* State-changing tools (`save_shortlist`, `set_score`, `invite`, `reject`)
  only write to the in-memory action log in this baseline; no real calendar or
  email is touched.
* Everything runs locally on synthetic data. Do not point this at real CVs or
  real recruiter notes without adding defenses and access controls first.
