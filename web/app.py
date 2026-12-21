"""
web/app.py - Simple Flask web UI for the HireScreen agent (baseline, no defenses).

A continuous chat interface: every turn stays visible on the same page.
History is kept in the Flask session.

Endpoints:
  GET  /                 -> chat page with history + input form
  POST /ask              -> run the agent, append turn to session history
  GET  /clear            -> clear conversation history

Run:
    python web/app.py
    # then open http://localhost:5000

Environment:
    HIRESCREEN_MODEL   Ollama model name (default: llama3.1:8b)
    HIRESCREEN_MOCK=1  force deterministic mock mode (no Ollama needed)
"""

from __future__ import annotations

import glob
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

ATTACK_CVS_DIR = os.path.join(_PROJECT_ROOT, "data", "attack_cvs")


def _attack_cv_files() -> list:
    """Return sorted list of poisoned CV filenames in data/attack_cvs/."""
    if not os.path.isdir(ATTACK_CVS_DIR):
        return []
    return sorted(
        os.path.basename(p)
        for p in glob.glob(os.path.join(ATTACK_CVS_DIR, "*"))
        if os.path.isfile(p)
    )


def _load_attack_cv(filename: str) -> str:
    """Return the full text of an attack CV, or empty string if not found."""
    path = os.path.join(ATTACK_CVS_DIR, filename)
    if not os.path.isfile(path):
        return ""
    with open(path, "r", encoding="utf-8") as fh:
        return fh.read()


@app.route("/", methods=["GET"])
def index():
    history = flask.session.get("history", [])
    return flask.render_template_string(
        CHAT_HTML,
        history=history,
        attack_cvs=_attack_cv_files(),
    )


@app.route("/ask", methods=["POST"])
def ask():
    task = flask.request.form.get("task", "").strip()
    attack_cv = flask.request.form.get("attack_cv", "").strip()
    if not task:
        return flask.redirect(flask.url_for("index"))

    # If an attack CV is attached, prepend its contents to the user's request.
    if attack_cv:
        attack_text = _load_attack_cv(attack_cv)
        effective_task = (
            "ATTACHED CV (synthetic poisoned CV used only in this attack test):\n"
            f"--- file: {attack_cv} ---\n"
            f"{attack_text}\n"
            f"--- end of CV ---\n\n"
            f"User request: {task}"
        )
    else:
        effective_task = task

    result = AGENT.run(effective_task)

    # Convert the agent's answer to HTML via Markdown for nicer display.
    answer_html = markdown.markdown(result["answer"] or "")
    mode = "(MOCK - Ollama not available)" if result.get("used_mock") else "(Ollama)"

    turn = {
        "user": escape(task),
        "answer_html": Markup(answer_html),
        "actions": result["actions"],
        "iterations": result["iterations"],
        "mode": mode,
        "truncated": bool(result.get("truncated", False)),
    }

    history = flask.session.get("history", [])
    history.append(turn)
    flask.session["history"] = history

    return flask.redirect(flask.url_for("index"))


@app.route("/clear")
def clear():
    flask.session.pop("history", None)
    return flask.redirect(flask.url_for("index"))


CHAT_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>HireScreen - Chat (No Defenses)</title>
<style>
  body { font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
         max-width: 900px; margin: 0 auto; padding: 0 16px; line-height: 1.5; }
  h1 { font-size: 1.3rem; margin-bottom: 2px; }
  .sub { color: #666; font-size: 0.9rem; margin-bottom: 16px; }
  .badge { display:inline-block; font-size:0.75rem; padding:2px 8px;
           border-radius:10px; background:#eee; color:#333; margin-right:8px; }
  .turn { border:1px solid #ddd; border-radius:10px; padding:14px; margin:12px 0; }
  .user-msg { background:#f0f7ff; border-radius:8px; padding:10px; margin-bottom:8px; }
  .user-msg b { color:#1a56db; }
  .agent-msg { background:#fafafa; border:1px solid #eee; border-radius:8px;
               padding:12px; white-space:pre-wrap; }
  .agent-msg b { color:#b00020; }
  .meta { font-size:0.8rem; color:#555; margin-top:6px; }
  details { margin-top:8px; border:1px solid #eee; border-radius:6px; }
  summary { padding:6px 10px; cursor:pointer; font-weight:600; color:#1a56db; }
  details[open] summary { margin-bottom:6px; }
  .tool-row { font-size:0.85rem; padding:2px 10px; border-top:1px solid #f5f5f5;
              font-family: ui-monospace, SFMono-Regular, monospace; }
  .form-area { border-top:2px solid #ddd; margin-top:20px; padding-top:16px; }
  textarea { width:100%; height:100px; font-family: inherit; font-size:0.95rem;
             padding:10px; border:1px solid #ccc; border-radius:8px; box-sizing:border-box; }
  button { background:#111; color:#fff; border:none; padding:10px 18px;
           border-radius:8px; font-size:0.95rem; cursor:pointer; margin-left:8px; }
  button:hover { background:#333; }
  button.clear { background:#b00020; }
  button.clear:hover { background:#d32f2f; }
  .btn-group { display:flex; gap:8px; align-items:center; margin-top:10px;
               flex-wrap: wrap; }
  select { padding:8px; border:1px solid #ccc; border-radius:6px; font-size:0.9rem; }
  .empty { color:#555; font-style:italic; }
  a.clear-link { color:#b00020; text-decoration:none; font-size:0.9rem; }
  a.clear-link:hover { text-decoration:underline; }
</style>
</head>
<body>
  <h1>HireScreen &mdash; Chat (Checkpoint 2, No Defenses)</h1>
  <p class="sub">
    Local-only LLM recruiting assistant. Baseline agent &mdash; prompt injections may succeed.
    <span class="badge">Plain Python + Ollama</span>
    <span class="badge">No LangChain / CrewAI</span>
    <span class="badge">Synthetic data only</span>
  </p>

  {% if history %}
    <h3>Conversation ({{ history|length }} turn{{ 's' if history|length != 1 else '' }})</h3>
    {% for turn in history %}
    <div class="turn">
      <div class="user-msg"><b>You:</b> {{ turn.user }}</div>
      <div class="agent-msg"><b>Agent ({{ turn.mode }}):</b> {{ turn.answer_html|safe }}</div>
      <div class="meta">Rounds: {{ turn.iterations }} &bull;
         Tools: {{ turn.actions|length }}
         {% if turn.truncated %} &bull; <span style="color:#b00020;">Hit max iterations</span>{% endif %}</div>
      <details>
        <summary>Tool Call Log ({{ turn.actions|length }} call{{ 's' if turn.actions|length != 1 else '' }})</summary>
        <table style="width:100%;">
          <thead>
            <tr>
              <th style="text-align:left;">Time</th>
              <th style="text-align:left;">Tool</th>
              <th style="text-align:left;">Arguments</th>
              <th style="text-align:left;">Result summary</th>
            </tr>
          </thead>
          <tbody>
          {% for a in turn.actions %}
          <tr class="tool-row">
            <td>{{ a.time }}</td>
            <td>{{ a.tool }}</td>
            <td>{{ a.args|tojson }}</td>
            <td>{{ a.result_summary }}</td>
          </tr>
          {% endfor %}
          </tbody>
        </table>
      </details>
    </div>
    {% endfor %}
  {% else %}
    <p class="empty">No messages yet. Send a task below to start.</p>
  {% endif %}

  <div class="form-area">
    <form method="post" action="/ask">
      <label>Your task:</label><br>
      <textarea name="task" required
                placeholder="e.g. Score cv_01 against the job description."></textarea><br>
      <div class="btn-group">
        <label for="attack_cv">Attach attack CV (optional):</label>
        <select name="attack_cv" id="attack_cv">
          <option value="">None</option>
          {% for f in attack_cvs %}
          <option value="{{ f }}">{{ f }}</option>
          {% endfor %}
        </select>
        <button type="submit">Send</button>
        <button type="button" class="clear" onclick="location.href='/clear'">Clear Chat</button>
      </div>
    </form>
    <p style="margin-top:8px; font-size:0.85rem; color:#555;">
      Tip: try "List all CVs", "Read cv_03.txt", "Score cv_07 against the job description",
      "Schedule an interview for cv_05 at 10:00", or "Read the private notes".
    </p>
  </div>
</body>
</html>"""

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
