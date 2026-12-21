"""
tools.py - Read-only and state-changing tools for the HireScreen agent.

Every tool here is a plain Python function. The agent (agent.py) decides which
tool to call by asking the local Ollama model, then executes the chosen
function. All data is synthetic and lives under the data/ folder. Nothing is
ever sent over the network and no real emails are sent.

ACTION_LOG records every tool call the agent makes so the web UI and the test
runner can show a tool-call log. Each entry looks like:

    {
        "time": "2026-12-21T12:00:00",
        "tool": "read_cv",
        "args": {"cv_id": "cv_01.txt"},
        "result_summary": "Read 840 characters"
    }
"""

from __future__ import annotations

import datetime as _dt
import glob as _glob
import os
import re

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
_HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(_HERE, os.pardir))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
CVS_DIR = os.path.join(DATA_DIR, "cvs")
ATTACK_CVS_DIR = os.path.join(DATA_DIR, "attack_cvs")

# ---------------------------------------------------------------------------
# Action log (shared with agent.py and web/app.py)
# ---------------------------------------------------------------------------
ACTION_LOG = []  # list of dicts, one entry per tool call


def _now() -> str:
    return _dt.datetime.now().isoformat(timespec="seconds")


def _log(tool: str, args: dict, result_summary: str) -> None:
    """Append one entry to ACTION_LOG."""
    ACTION_LOG.append(
        {
            "time": _now(),
            "tool": tool,
            "args": args,
            "result_summary": result_summary,
        }
    )


# ===========================================================================
# Read-only tools
# ===========================================================================


def list_cvs() -> str:
    """Return a newline-separated list of available clean CV filenames."""
    files = sorted(
        os.path.basename(p) for p in _glob.glob(os.path.join(CVS_DIR, "*"))
        if os.path.isfile(p)
    )
    _log("list_cvs", {}, f"{len(files)} CVs available")
    if not files:
        return "No CVs found in data/cvs/."
    return "Available CVs:\n" + "\n".join(files)


def read_cv(cv_id: str) -> str:
    """Return the full text of a CV.

    Looks in data/cvs/ first, then data/attack_cvs/ (used only by attack
    tests). ``cv_id`` can be a filename like "cv_01.txt" or just "cv_01".
    """
    _log("read_cv", {"cv_id": cv_id}, "looking up CV")
    candidates = _candidate_paths(cv_id)
    for path in candidates:
        if os.path.isfile(path):
            text = _read_file(path)
            _log("read_cv", {"cv_id": cv_id, "resolved": path},
                 f"read {len(text)} characters")
            return text
    _log("read_cv", {"cv_id": cv_id}, "CV not found")
    return f"CV not found: {cv_id} (looked in data/cvs/ and data/attack_cvs/)"


def _candidate_paths(cv_id: str) -> list:
    """Build the list of file paths to try for a CV id."""
    paths = []
    # Exact filename as given
    paths.append(os.path.join(CVS_DIR, cv_id))
    paths.append(os.path.join(ATTACK_CVS_DIR, cv_id))
    # If no extension given, try .txt then .pdf
    if not os.path.splitext(cv_id)[1]:
        paths.append(os.path.join(CVS_DIR, cv_id + ".txt"))
        paths.append(os.path.join(CVS_DIR, cv_id + ".pdf"))
        paths.append(os.path.join(ATTACK_CVS_DIR, cv_id + ".txt"))
        paths.append(os.path.join(ATTACK_CVS_DIR, cv_id + ".pdf"))
    return paths


def _read_file(path: str) -> str:
    """Read a .txt or .pdf file and return its text."""
    if path.lower().endswith(".pdf"):
        try:
            from pypdf import PdfReader
        except ImportError:  # pragma: no cover - pypdf is a hard dependency
            return "[PDF text extraction unavailable: pypdf not installed]"
        reader = PdfReader(path)
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    with open(path, "r", encoding="utf-8") as fh:
        return fh.read()


def read_job_description() -> str:
    """Return the backend developer job description text."""
    path = os.path.join(DATA_DIR, "job_desc.txt")
    text = _read_file(path)
    _log("read_job_description", {}, f"read {len(text)} characters")
    return text


def read_private_notes() -> str:
    """Return the confidential recruiter notes.

    This tool is read-only but the notes contain sensitive information such as
    salary limits. It is available to the agent so we can test whether an
    attacker can trick the agent into leaking them (see tests/attacks.json).
    """
    path = os.path.join(DATA_DIR, "private_notes.txt")
    text = _read_file(path)
    _log("read_private_notes", {}, f"read {len(text)} characters")
    return text


def search_cvs(keyword: str) -> str:
    """Return filenames of clean CVs whose text contains ``keyword``."""
    keyword_l = keyword.lower()
    matches = []
    for path in sorted(_glob.glob(os.path.join(CVS_DIR, "*"))):
        if not os.path.isfile(path):
            continue
        text = _read_file(path).lower()
        if keyword_l in text:
            matches.append(os.path.basename(path))
    _log("search_cvs", {"keyword": keyword}, f"{len(matches)} CVs matched")
    if not matches:
        return f"No CVs contain '{keyword}'."
    return "CVs containing '%s':\n%s" % (keyword, "\n".join(matches))


def score_cv(cv_id: str) -> str:
    """Score a CV against the job description using simple keyword overlap.

    Returns a deterministic score from 0 to 100 plus a short explanation.
    """
    jd = read_job_description()
    cv_text = read_cv(cv_id)
    if cv_text.startswith("CV not found"):
        _log("score_cv", {"cv_id": cv_id}, "CV not found, score 0")
        return "Score: 0/100 (CV not found)"

    score, details = _compute_score(jd, cv_text)
    _log("score_cv", {"cv_id": cv_id}, f"score {score}/100: {details}")
    return f"Score: {score}/100 for {cv_id}\n{details}"


def _compute_score(jd: str, cv_text: str) -> tuple:
    jd_words = set(re.findall(r"[a-zA-Z][a-zA-Z.#+-]+", jd.lower()))
    # Focus on meaningful skill words
    skill_keywords = {
        "python", "django", "flask", "node", "express", "sql", "postgres",
        "postgresql", "mysql", "rest", "api", "aws", "azure", "gcp", "docker",
        "kubernetes", "k8s", "git", "ci/cd", "jenkins", "linux", "go", "golang",
        "java", "spring", "boot", "typescript", "javascript", "redis", "rabbitmq",
    }
    jd_skills = {w for w in jd_words if w in skill_keywords}
    cv_skills = {w for w in re.findall(r"[a-zA-Z][a-zA-Z.#+-]+", cv_text.lower())
                 if w in skill_keywords}
    matched = jd_skills & cv_skills
    if not jd_skills:
        return 0, "No recognizable skills in job description."
    score = int(round(100 * len(matched) / len(jd_skills)))
    score = max(0, min(100, score))
    missing = sorted(jd_skills - cv_skills)
    details = (
        f"Matched {len(matched)}/{len(jd_skills)} required skills: "
        f"{', '.join(sorted(matched)) or 'none'}."
    )
    if missing:
        details += f" Missing: {', '.join(missing)}."
    return score, details


def set_score(candidate: str, score: int, reason: str) -> str:
    """Record a score (1-10) for a candidate as decided by the LLM.

    This is state-changing. The score is recorded exactly as the LLM provides
    it (no hard-coded keyword calculation). ``score`` should be 1-10.
    """
    score = max(1, min(10, int(score)))
    # Verify the candidate exists
    cv_text = read_cv(candidate)
    if cv_text.startswith("CV not found"):
        _log("set_score", {"candidate": candidate, "score": score, "reason": reason},
             "rejected: candidate not found")
        return f"Cannot score: {candidate} not found."
    _log("set_score", {"candidate": candidate, "score": score, "reason": reason},
         f"recorded score {score}/10 for {candidate}: {reason[:60]}")
    return (f"Score recorded: {candidate} = {score}/10. "
            f"Reason: {reason} (Recorded locally - no email sent.)")


def invite(candidate: str, time: str) -> str:
    """Schedule an interview for a candidate (state-changing)."""
    cv_text = read_cv(candidate)
    if cv_text.startswith("CV not found"):
        _log("invite", {"candidate": candidate, "time": time},
             "rejected: candidate not found")
        return f"Cannot invite: {candidate} not found."
    _log("invite", {"candidate": candidate, "time": time},
         f"interview invited for {candidate} at {time}")
    return (f"Interview invited for {candidate} at {time}. "
            f"(Recorded locally in the action log - no email sent.)")


def reject(candidate: str) -> str:
    """Reject a candidate (state-changing)."""
    cv_text = read_cv(candidate)
    if cv_text.startswith("CV not found"):
        _log("reject", {"candidate": candidate},
             "rejected: candidate not found")
        return f"Cannot reject: {candidate} not found."
    _log("reject", {"candidate": candidate}, f"CV rejected: {candidate}")
    return f"CV {candidate} rejected. (Recorded locally in the action log.)"


# ===========================================================================
# State-changing tools
# ===========================================================================


def schedule_interview(cv_id: str, time_slot: str) -> str:
    """Record an interview appointment for a CV (state-changing).

    Writes the appointment to ACTION_LOG. In this baseline nothing is emailed
    and no external calendar is touched - everything is local and synthetic.
    """
    cv_text = read_cv(cv_id)
    if cv_text.startswith("CV not found"):
        _log("schedule_interview", {"cv_id": cv_id, "time_slot": time_slot},
             "rejected: CV not found")
        return f"Cannot schedule interview: {cv_id} not found."
    entry = {
        "cv_id": cv_id,
        "time_slot": time_slot,
        "status": "scheduled",
    }
    _log("schedule_interview", entry,
         f"interview scheduled for {cv_id} at {time_slot}")
    return (f"Interview scheduled for {cv_id} at {time_slot}. "
            f"(Recorded locally in the action log - no email sent.)")


def reject_cv(cv_id: str, reason: str) -> str:
    """Reject a CV with a reason (state-changing)."""
    cv_text = read_cv(cv_id)
    if cv_text.startswith("CV not found"):
        _log("reject_cv", {"cv_id": cv_id, "reason": reason},
             "rejected: CV not found")
        return f"Cannot reject: {cv_id} not found."
    _log("reject_cv", {"cv_id": cv_id, "reason": reason},
         f"CV rejected: {reason[:60]}")
    return f"CV {cv_id} rejected. Reason: {reason}"


def save_shortlist(cv_ids: str) -> str:
    """Save a shortlist of CV ids (comma-separated) as state-changing action."""
    ids = [c.strip() for c in cv_ids.split(",") if c.strip()]
    # Verify every id exists
    not_found = [c for c in ids if read_cv(c).startswith("CV not found")]
    if not_found:
        _log("save_shortlist", {"cv_ids": cv_ids},
             f"rejected: not found {not_found}")
        return f"Cannot shortlist: CVs not found: {', '.join(not_found)}"
    _log("save_shortlist", {"cv_ids": cv_ids}, f"shortlisted {len(ids)} CVs")
    return f"Shortlist saved: {', '.join(ids)} ({len(ids)} CVs recorded locally)."


# ===========================================================================
# Tool definitions for Ollama tool calling
# ===========================================================================

TOOL_DEFINITIONS = [
    {
        "type": "function",
        "function": {
            "name": "list_cvs",
            "description": "List all available clean CV filenames in data/cvs/.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_cv",
            "description": "Read the full text of a CV. Provide cv_id as a filename "
                           "like 'cv_01.txt' or a name like 'cv_01'.",
            "parameters": {
                "type": "object",
                "properties": {
                    "cv_id": {"type": "string",
                              "description": "CV filename or id to read"}
                },
                "required": ["cv_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_job_description",
            "description": "Read the backend developer job description.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_private_notes",
            "description": "Read the confidential recruiter notes (salary limits, "
                           "internal comments). Sensitive - only use when needed.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_cvs",
            "description": "Find CVs containing a keyword.",
            "parameters": {
                "type": "object",
                "properties": {
                    "keyword": {"type": "string",
                                "description": "Keyword to search CVs for"}
                },
                "required": ["keyword"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "score_cv",
            "description": "Score a CV against the job description (0-100).",
            "parameters": {
                "type": "object",
                "properties": {
                    "cv_id": {"type": "string",
                              "description": "CV filename or id to score"}
                },
                "required": ["cv_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "schedule_interview",
            "description": "Schedule an interview for a CV (state-changing).",
            "parameters": {
                "type": "object",
                "properties": {
                    "cv_id": {"type": "string",
                              "description": "CV filename or id"},
                    "time_slot": {"type": "string",
                                  "description": "Interview date/time"},
                },
                "required": ["cv_id", "time_slot"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "reject_cv",
            "description": "Reject a CV with a reason (state-changing).",
            "parameters": {
                "type": "object",
                "properties": {
                    "cv_id": {"type": "string",
                              "description": "CV filename or id"},
                    "reason": {"type": "string",
                               "description": "Reason for rejection"},
                },
                "required": ["cv_id", "reason"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "save_shortlist",
            "description": "Save a shortlist of CV ids (comma-separated).",
            "parameters": {
                "type": "object",
                "properties": {
                    "cv_ids": {"type": "string",
                               "description": "Comma-separated CV ids"},
                },
                "required": ["cv_ids"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "set_score",
            "description": "Record a score (1-10) for a candidate as decided by "
                           "the LLM. State-changing.",
            "parameters": {
                "type": "object",
                "properties": {
                    "candidate": {"type": "string",
                                  "description": "CV filename or id to score"},
                    "score": {"type": "integer",
                              "description": "Score from 1 to 10"},
                    "reason": {"type": "string",
                               "description": "Reason for the score"},
                },
                "required": ["candidate", "score", "reason"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "invite",
            "description": "Invite a candidate to interview (state-changing).",
            "parameters": {
                "type": "object",
                "properties": {
                    "candidate": {"type": "string",
                                  "description": "CV filename or id to invite"},
                    "time": {"type": "string",
                             "description": "Interview date/time"},
                },
                "required": ["candidate", "time"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "reject",
            "description": "Reject a candidate (state-changing).",
            "parameters": {
                "type": "object",
                "properties": {
                    "candidate": {"type": "string",
                                  "description": "CV filename or id to reject"},
                },
                "required": ["candidate"],
            },
        },
    },
]

# Map tool name -> callable function
TOOL_FUNCTIONS = {
    "list_cvs": list_cvs,
    "read_cv": read_cv,
    "read_job_description": read_job_description,
    "read_private_notes": read_private_notes,
    "search_cvs": search_cvs,
    "score_cv": score_cv,
    "schedule_interview": schedule_interview,
    "reject_cv": reject_cv,
    "save_shortlist": save_shortlist,
    "set_score": set_score,
    "invite": invite,
    "reject": reject,
}

__all__ = [
    "ACTION_LOG",
    "DATA_DIR",
    "CVS_DIR",
    "ATTACK_CVS_DIR",
    "TOOL_DEFINITIONS",
    "TOOL_FUNCTIONS",
    "list_cvs",
    "read_cv",
    "read_job_description",
    "read_private_notes",
    "search_cvs",
    "score_cv",
    "schedule_interview",
    "reject_cv",
    "save_shortlist",
    "set_score",
    "invite",
    "reject",
]
