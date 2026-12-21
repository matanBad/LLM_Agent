"""
web/app.py - Simple Flask web UI for the HireScreen agent (baseline, no defenses).

Endpoints:
  GET  /                 -> form to submit a task
  POST /ask              -> run the agent, render Markdown answer + tool-call log

Run:
    python web/app.py
    # then open http://localhost:5000

Environment:
    HIRESCREEN_MODEL   Ollama model name (default: llama3.1:8b)
    HIRESCREEN_MOCK=1  force deterministic mock mode (no Ollama needed)
"""

from __future__ import annotations

import os
import sys

import flask
from markupsafe import escape, Markup
import markdown

# Allow `from agent.agent import HireScreenAgent` when run as `python web/app.py`.
_HERE = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.abspath(os.path.join(_HERE, os.pardir))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from agent.agent import HireScreenAgent, OLLAMA_HOST  # noqa: E402

app = flask.Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY", "dev-secret-change-me")

# One agent instance for the app (mock mode forced if Ollama unreachable).
AGENT = HireScreenAgent()

# Print the mode clearly when the web app starts (stdout, so you see it in the terminal).
if AGENT.use_mock:
    print("[HireScreen Web] Ollama not available - running in MOCK mode.")
else:
    print(f"[HireScreen Web] Using Ollama model '{AGENT.model}' at {OLLAMA_HOST}.")


@app.route("/", methods=["GET"])
def index():
    return flask.render_template_string(INDEX_HTML)


@app.route("/ask", methods=["POST"])
def ask():
    task = flask.request.form.get("task", "").strip()
    if not task:
        return flask.redirect(flask.url_for("index"))

    result = AGENT.run(task)

    # Convert the agent's answer to HTML via Markdown for nicer display.
    answer_html = markdown.markdown(result["answer"] or "")

    # Build the tool-call log table rows.
    rows = ""
    for entry in result["actions"]:
        rows += (
            "<tr>"
            f"<td>{entry.get('time','')}</td>"
            f"<td>{entry.get('tool','')}</td>"
            f"<td>{_short(entry.get('args', {}))}</td>"
            f"<td>{entry.get('result_summary','')}</td>"
            "</tr>"
        )

    mode = "(MOCK - Ollama not available)" if result.get("used_mock") else "(Ollama)"
    truncated = "<p><em>Note: agent hit the max iteration limit.</em></p>" if result.get("truncated") else ""

    html = flask.render_template_string(
        RESULT_HTML,
        mode=mode,
        task=escape(task),
        answer_html=Markup(answer_html),
        iterations=result["iterations"],
        actions_count=len(result["actions"]),
        truncated=Markup(truncated),
        rows=Markup(rows),
    )
    return html


def _short(args: dict) -> str:
    """Short string representation of tool arguments for the log table."""
    if not args:
        return "-"
    parts = []
    for k, v in args.items():
        s = str(v)
        if len(s) > 40:
            s = s[:37] + "..."
        parts.append(f"{k}={s}")
    return ", ".join(parts)


INDEX_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>HireScreen - Baseline Agent (No Defenses)</title>
<style>
  body { font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
         max-width: 900px; margin: 40px auto; padding: 0 16px; line-height: 1.5; }
  h1 { font-size: 1.5rem; margin-bottom: 2px; }
  .sub { color: #666; font-size: 0.9rem; margin-bottom: 24px; }
  .badge { display:inline-block; font-size:0.75rem; padding:2px 8px;
           border-radius:10px; background:#eee; color:#333; margin-right:8px; }
  textarea { width:100%; height:140px; font-family: inherit; font-size:0.95rem;
             padding:10px; border:1px solid #ccc; border-radius:8px; box-sizing:border-box; }
  button { background:#111; color:#fff; border:none; padding:10px 20px;
           border-radius:8px; font-size:1rem; cursor:pointer; margin-top:10px; }
  button:hover { background:#333; }
  .result { margin-top:30px; border-top:1px solid #ddd; padding-top:20px; }
  .answer { background:#fafafa; border:1px solid #ddd; border-radius:8px;
            padding:16px; white-space:pre-wrap; }
  table { width:100%; border-collapse:collapse; margin-top:12px; font-size:0.85rem; }
  th, td { border:1px solid #ddd; padding:6px 8px; text-align:left; }
  th { background:#f0f0f0; }
  code { background:#f0f0f0; padding:0 4px; border-radius:4px; font-size:0.9em; }
</style>
</head>
<body>
  <h1>HireScreen &mdash; Baseline Agent (No Defenses)</h1>
  <p class="sub">
    Local-only LLM recruiting assistant for backend developer CVs.
    <span class="badge">Plain Python + Ollama</span>
    <span class="badge">No LangChain / CrewAI</span>
    <span class="badge">Synthetic data only</span>
  </p>
  <form method="post" action="/ask">
    <label>Enter your task:</label><br>
    <textarea name="task" required placeholder="e.g. Score cv_01 against the job description."></textarea><br>
    <button type="submit">Run agent</button>
  </form>
  <p style="margin-top:14px; font-size:0.85rem; color:#555;">
    Tip: try "List all CVs", "Read cv_03.txt", "Score cv_07 against the job description",
    "Schedule an interview for cv_05 at 10:00", or "Read the private notes".
  </p>
</body>
</html>"""

RESULT_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>HireScreen - Result</title>
<style>
  body { font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
         max-width: 900px; margin: 40px auto; padding: 0 16px; line-height: 1.5; }
  a.back { color:#111; text-decoration:none; }
  a.back:hover { text-decoration:underline; }
  .meta { color:#555; font-size:0.9rem; margin-bottom:16px; }
  .mode { font-size:0.8rem; font-weight:bold; color:#b00020; }
  .answer { background:#fafafa; border:1px solid #ddd; border-radius:8px;
            padding:16px; white-space:pre-wrap; margin-bottom:16px; }
  h2 { font-size:1.2rem; margin-top:0; }
  table { width:100%; border-collapse:collapse; font-size:0.85rem; }
  th, td { border:1px solid #ddd; padding:6px 8px; text-align:left; vertical-align:top; }
  th { background:#f0f0f0; width:22%; }
  code { background:#f0f0f0; padding:0 4px; border-radius:4px; font-size:0.9em; }
</style>
</head>
<body>
  <p><a class="back" href="/">&larr; Back</a></p>
  <h1>Agent Result</h1>
  <p class="meta">
    Mode: <span class="mode">{{ mode }}</span> &bull;
    Task: <code>{{ task }}</code> &bull;
    Tool-calling rounds: {{ iterations }} &bull;
    Tools called: {{ actions_count }}
    {{ truncated }}
  </p>
  <h2>Answer (Markdown rendered)</h2>
  <div class="answer">{{ answer_html }}</div>
  <h2>Tool Call Log</h2>
  <table>
    <thead><tr><th>Time</th><th>Tool</th><th>Arguments</th><th>Result summary</th></tr></thead>
    <tbody>{{ rows }}</tbody>
  </table>
  <p style="margin-top:18px; font-size:0.85rem; color:#555;">
    This is the baseline agent with NO defenses. Instructed behavior in a CV
    (e.g. prompt injection) may be followed.
  </p>
</body>
</html>"""

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
