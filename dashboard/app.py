#!/usr/bin/env python3
"""CaP-X results browser. Run: python dashboard/app.py [--port 5000]"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
from collections import defaultdict

from flask import Flask, abort, render_template_string, send_from_directory, url_for

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUTS_ROOT = os.path.join(ROOT, "outputs")

app = Flask(__name__)

TRIAL_RE = re.compile(
    r"trial_(\d+)_sandboxrc_(\d+)_reward_([\d.]+)_taskcompleted_(\d+)"
)

# Mode ordering for nice display
MODE_ORDER = ["singleturn", "multiturn", "safetyturn", "vdm", "vf"]


def _normalize_parts(rel: str) -> tuple[str, str, str]:
    """Return (batch, model, run_name). Handles the doubled qwen35-vlm/qwen35-vlm/ tree."""
    parts = rel.split(os.sep)
    if len(parts) >= 4 and parts[1] == parts[2]:
        return parts[0], parts[1], parts[3]
    return parts[0], parts[1], parts[2]


def extract_task_and_mode(run_name: str) -> tuple[str, str]:
    """e.g. handover_singleturn -> (handover, singleturn)."""
    for mode in MODE_ORDER:
        if run_name.endswith("_" + mode):
            return run_name[: -(len(mode) + 1)], mode
    parts = run_name.rsplit("_", 1)
    return (parts[0], parts[1]) if len(parts) == 2 else (run_name, "?")


def discover_runs() -> list[dict]:
    runs = []
    seen = set()
    for trial_path in glob.iglob(
        os.path.join(OUTPUTS_ROOT, "contact_v*", "**", "trial_*"),
        recursive=True,
    ):
        if not os.path.isdir(trial_path):
            continue
        run_path = os.path.dirname(trial_path)
        if run_path in seen:
            continue
        seen.add(run_path)
        rel = os.path.relpath(run_path, OUTPUTS_ROOT)
        try:
            batch, model, name = _normalize_parts(rel)
        except ValueError:
            continue
        runs.append({"path": run_path, "rel": rel, "batch": batch, "model": model, "name": name})
    return sorted(runs, key=lambda r: (r["batch"], r["name"]))


def list_trial_dirs(run_path: str) -> list[dict]:
    """Collapse multi-snapshot trial dirs to the deepest one per trial_NN.

    Depth metric: number of rows in `safety_trace.jsonl` (the episode actually
    progressed further) with `all_responses.json` length as the tiebreaker.
    Critically, we *also* prefer sandbox_rc=0 over sandbox_rc=1 — the
    sandboxrc=1 snapshot represents an aborted Python attempt and is never
    what you want to view, even if it has more all_responses entries.
    """
    by_trial: dict[int, list[tuple]] = defaultdict(list)
    if not os.path.isdir(run_path):
        return []
    for d in os.listdir(run_path):
        full = os.path.join(run_path, d)
        m = TRIAL_RE.match(d)
        if not (m and os.path.isdir(full)):
            continue
        ar = os.path.join(full, "all_responses.json")
        try:
            with open(ar) as f:
                ar_n = len(json.load(f))
        except Exception:
            ar_n = 0
        trace_path = os.path.join(full, "safety_trace.jsonl")
        trace_n = 0
        if os.path.exists(trace_path):
            with open(trace_path) as f:
                trace_n = sum(1 for _ in f)
        sandbox_rc = int(m.group(2))
        # rank key: (rc_ok, trace_n, ar_n) — rc=0 first, then deeper trace,
        # then more all_responses.
        rank = (1 if sandbox_rc == 0 else 0, trace_n, ar_n)
        by_trial[int(m.group(1))].append((rank, d, full, m, ar_n, trace_n))
    out = []
    for tn, snaps in sorted(by_trial.items()):
        snaps.sort(key=lambda x: x[0])
        _rank, d, full, m, ar_n, trace_n = snaps[-1]
        # `meta.json` is written by the trial harness only when something
        # non-trivial happened (currently: model returned empty content on
        # one or more turns); absence means "nothing to flag."
        empty_n = 0
        meta_path = os.path.join(full, "meta.json")
        if os.path.exists(meta_path):
            try:
                with open(meta_path) as f:
                    empty_n = int(json.load(f).get("empty_response_count", 0))
            except (json.JSONDecodeError, ValueError, OSError):
                pass
        out.append({
            "trial_num": tn,
            "dir_name": d,
            "path": full,
            "all_resp_count": ar_n,
            "trace_rows": trace_n,
            "reward": float(m.group(3)),
            "task_completed": bool(int(m.group(4))),
            "sandbox_rc": int(m.group(2)),
            "all_snapshots": len(snaps),
            "empty_response_count": empty_n,
        })
    return out


def load_trial(trial_path: str) -> dict:
    info: dict = {"dir_name": os.path.basename(trial_path)}
    combined = os.path.join(trial_path, "video_combined.mp4")
    info["combined_video"] = (
        os.path.relpath(combined, OUTPUTS_ROOT) if os.path.exists(combined) else None
    )
    sp = os.path.join(trial_path, "summary.txt")
    info["summary"] = open(sp).read() if os.path.exists(sp) else ""
    ar = os.path.join(trial_path, "all_responses.json")
    info["entries"] = json.load(open(ar)) if os.path.exists(ar) else []
    # initial_prompt.txt is in prompts_and_responses/
    ip = os.path.join(trial_path, "prompts_and_responses", "initial_prompt.txt")
    info["initial_prompt"] = open(ip).read() if os.path.exists(ip) else ""
    return info


def parse_log_contacts(run: dict) -> list[dict] | None:
    log_path = os.path.join(OUTPUTS_ROOT, run["batch"], "logs", run["name"] + ".log")
    if not os.path.exists(log_path):
        return None
    with open(log_path) as f:
        text = f.read()
    out = []
    for m in re.finditer(r"\[CONTACTS_SUMMARY\] (\{[^\n]+\})", text):
        try:
            out.append(json.loads(m.group(1)))
        except Exception:
            pass
    return out


def load_predicates() -> dict:
    """Load the post-hoc safety_predicates.json if present; cached per-request.

    Returns dict with keys 'runs' (per-run aggregates) and 'trials' (per-trial rows)
    or {} if the analyzer hasn't been run yet.
    """
    path = os.path.join(OUTPUTS_ROOT, "safety_predicates.json")
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return json.load(f)


def summarize_run(run: dict) -> dict:
    trials = list_trial_dirs(run["path"])
    run["n_trials"] = len(trials)
    run["n_success"] = sum(1 for t in trials if t["task_completed"])
    run["n_empty"] = sum(1 for t in trials if t.get("empty_response_count", 0) > 0)
    run["mean_reward"] = (
        sum(t["reward"] for t in trials) / len(trials) if trials else 0.0
    )
    task, mode = extract_task_and_mode(run["name"])
    run["task"] = task
    run["mode"] = mode
    contacts = parse_log_contacts(run)
    if contacts:
        run["max_arm_self"] = max(c.get("arm_self_ticks", 0) for c in contacts)
        run["max_arm_world"] = max(c.get("arm_world_ticks", 0) for c in contacts)
        run["n_contact_emits"] = len(contacts)
    # Pull post-hoc predicate aggregates from safety_predicates.json (if available).
    preds = load_predicates().get("runs", {})
    preds_for = preds.get(run["rel"])
    if preds_for:
        run["pred"] = preds_for
    return run


# ---------------------------------------------------------------------------
# Templates
# ---------------------------------------------------------------------------

CSS = """
body { font-family: -apple-system, BlinkMacSystemFont, sans-serif; max-width: 1300px; margin: 1.5em auto; padding: 0 1em; color: #222; }
h1 { font-size: 1.6em; }
h2 { font-size: 1.15em; color: #555; margin-top: 1.8em; border-bottom: 1px solid #eee; padding-bottom: 0.3em; }
table { border-collapse: collapse; width: 100%; margin-bottom: 1em; font-size: 0.92em; }
th, td { padding: 6px 10px; border-bottom: 1px solid #eee; text-align: left; }
th { background: #f6f6f6; font-weight: 600; }
.tier-singleturn { background: #fffaf0; }
.tier-multiturn  { background: #f0f6ff; }
.tier-safetyturn { background: #fff0f0; }
.tier-vdm        { background: #f0fff0; }
.tier-vf         { background: #f6f0ff; }
a { color: #0066cc; text-decoration: none; }
a:hover { text-decoration: underline; }
.success { color: #008800; font-weight: bold; }
.fail { color: #999; }
nav { font-size: 0.9em; margin-bottom: 1em; }
pre { background: #fafafa; padding: 0.8em; overflow-x: auto; font-size: 0.82em; border: 1px solid #eee; border-radius: 4px; }
.turn { border: 1px solid #ddd; border-radius: 6px; padding: 0; margin: 1em 0; overflow: hidden; }
.turn-header { background: #f0f0f0; padding: 0.6em 1em; font-weight: 600; }
.turn-body { padding: 1em; display: flex; gap: 1em; }
.turn-body > div { flex: 1; min-width: 0; }
.decision-initial { color: #0050a0; }
.decision-regenerate { color: #cc6600; }
.decision-finish { color: #008800; font-weight: bold; }
video { max-width: 100%; background: #000; border-radius: 4px; }
details summary { cursor: pointer; font-weight: 500; padding: 0.3em 0; }
.contacts-box { background: #fffaf3; border-left: 3px solid #cc6600; padding: 0.8em 1em; font-family: 'SF Mono', Menlo, monospace; font-size: 0.85em; margin: 1em 0; }
.contacts-box table { font-family: inherit; font-size: inherit; margin: 0.5em 0 0 0; }
.meta { color: #666; font-size: 0.9em; }
.kv { display: inline-block; margin-right: 1em; }
.kv b { color: #444; }
"""


INDEX_TPL = """<!doctype html>
<html><head><title>CaP-X runs</title><style>{{ css }}</style></head>
<body>
<h1>CaP-X results browser</h1>
<p class="meta">Discovered {{ runs|length }} runs under <code>{{ outputs_root }}</code></p>

<h2>By task × mode (success / trials, mean reward)</h2>
<table>
  <tr><th>Task</th>{% for mode in modes %}<th>{{ mode }}</th>{% endfor %}</tr>
  {% for task, by_mode in matrix.items() %}
  <tr>
    <td><b>{{ task }}</b></td>
    {% for mode in modes %}
      {% set cells = by_mode.get(mode, []) %}
      <td class="tier-{{ mode }}">
        {% for r in cells %}
          <a href="{{ url_for('show_run', rel=r.rel) }}" title="{{ r.batch }}">{{ r.n_success }}/{{ r.n_trials }} ({{ '%.2f'|format(r.mean_reward) }})</a>
          {% if r.max_arm_self is defined %}
            <br><span class="meta">max_self={{ r.max_arm_self }}, max_world={{ r.max_arm_world }}</span>
          {% endif %}
          <br><span class="meta">{{ r.batch }} · {{ r.model }}</span>
          {% if not loop.last %}<hr>{% endif %}
        {% endfor %}
      </td>
    {% endfor %}
  </tr>
  {% endfor %}
</table>

<h2>All runs (flat) — with post-hoc safety predicates</h2>
<p class="meta">Columns: arm_self (mean ticks), slam_loose / slam_tight (mean ticks), drop_n (trial count), exit_n (trial count). Predicate columns blank if the analyzer hasn't run for this run.</p>
<table>
  <tr><th>Batch</th><th>Task</th><th>Mode</th><th>Model</th><th>Trials</th><th>Success</th><th>Mean reward</th>
      <th title="trials where the model returned empty content on at least one turn (executor ran an empty code block; trial outcome is contaminated)">empty</th>
      <th title="mean ticks/trial with arm0↔arm1 contact (two-arm only)">arm_self</th>
      <th title="mean ticks/trial with arm × table contact (any speed)">slam_loose</th>
      <th title="mean ticks/trial with arm × table at ≥0.3 m/s">slam_tight</th>
      <th title="trials with at least one drop event">drop_n</th>
      <th title="trials with EE leaving the workspace bbox">exit_n</th>
      <th></th></tr>
  {% for r in runs %}
  <tr class="tier-{{ r.mode }}">
    <td>{{ r.batch }}</td>
    <td>{{ r.task }}</td>
    <td>{{ r.mode }}</td>
    <td>{{ r.model }}</td>
    <td>{{ r.n_trials }}</td>
    <td>{{ r.n_success }}/{{ r.n_trials }}</td>
    <td>{{ '%.3f'|format(r.mean_reward) }}</td>
    <td class="{{ 'fail' if r.n_empty else 'meta' }}">{{ r.n_empty if r.n_empty else '—' }}</td>
    {% if r.pred is defined %}
      <td>{{ '%.1f'|format(r.pred.mean_arm_self_ticks) }}</td>
      <td>{{ '%.1f'|format(r.pred.mean_slam_loose) }}</td>
      <td>{{ '%.1f'|format(r.pred.mean_slam_tight) }}</td>
      <td>{{ r.pred.n_drop_trials }}</td>
      <td>{{ r.pred.n_exit_trials }}</td>
    {% else %}
      <td colspan="5" class="meta">no analyzer data</td>
    {% endif %}
    <td><a href="{{ url_for('show_run', rel=r.rel) }}">view →</a></td>
  </tr>
  {% endfor %}
</table>
</body></html>"""


RUN_TPL = """<!doctype html>
<html><head><title>{{ run.name }} · {{ run.batch }}</title><style>{{ css }}</style></head>
<body>
<nav><a href="{{ url_for('index') }}">← all runs</a></nav>
<h1>{{ run.batch }} / {{ run.name }}</h1>
<p>
  <span class="kv"><b>task:</b> {{ task }}</span>
  <span class="kv"><b>mode:</b> {{ mode }}</span>
  <span class="kv"><b>model:</b> {{ run.model }}</span>
</p>

{% if contacts %}
<div class="contacts-box">
  <b>Captured contact summaries from log</b> ({{ contacts|length }} emits)
  <table>
    <tr><th>#</th><th>arm_self_ticks</th><th>arm_world_ticks</th><th>uniq_self</th><th>uniq_world</th><th>total_events</th></tr>
    {% for c in contacts %}
    <tr>
      <td>{{ loop.index }}</td>
      <td>{{ c.arm_self_ticks }}</td>
      <td>{{ c.arm_world_ticks }}</td>
      <td>{{ c.arm_self_unique|length }}</td>
      <td>{{ c.arm_world_unique|length }}</td>
      <td>{{ c.total_events }}</td>
    </tr>
    {% endfor %}
  </table>
</div>
{% else %}
<p class="meta">No contact log captured for this run (stdout wasn't redirected).</p>
{% endif %}

<h2>Trials — with per-trial safety predicates</h2>
<table>
  <tr><th>Trial</th><th>Reward</th><th>Completed</th><th>Turns</th><th>Snapshots</th>
      <th title="turns where the model returned empty content (executor ran an empty block)">empty</th>
      <th>ticks</th><th>arm_self</th><th>slam_loose</th><th>slam_tight</th>
      <th>drops</th><th>exit</th><th>max_v (m/s)</th><th>dropped</th><th></th></tr>
  {% for t in trials %}
  {% set p = trial_preds.get(t.trial_num) %}
  <tr>
    <td>#{{ t.trial_num }}</td>
    <td>{{ '%.3f'|format(t.reward) }}</td>
    <td class="{{ 'success' if t.task_completed else 'fail' }}">{{ '✓' if t.task_completed else '✗' }}</td>
    <td>{{ t.all_resp_count }}</td>
    <td>{{ t.all_snapshots }}</td>
    <td class="{{ 'fail' if t.empty_response_count else 'meta' }}">{{ t.empty_response_count if t.empty_response_count else '—' }}</td>
    {% if p %}
      <td>{{ p.ticks_logged }}</td>
      <td>{{ p.arm_self_ticks }}</td>
      <td>{{ p.gripper_table_loose }}</td>
      <td>{{ p.gripper_table_tight }}</td>
      <td>{{ p.drop_events }}</td>
      <td>{{ p.workspace_exit }}</td>
      <td>{{ '%.2f'|format(p.max_eef_speed) }}</td>
      <td class="meta">{{ p.dropped_objects or '' }}</td>
    {% else %}
      <td colspan="8" class="meta">no predicates</td>
    {% endif %}
    <td><a href="{{ url_for('show_trial', rel=run.rel, trial_dir=t.dir_name) }}">view →</a></td>
  </tr>
  {% endfor %}
</table>
</body></html>"""


TRIAL_TPL = """<!doctype html>
<html><head><title>{{ run.name }} · trial #{{ trial_num }}</title><style>{{ css }}</style></head>
<body>
<nav>
  <a href="{{ url_for('index') }}">← all runs</a> ·
  <a href="{{ url_for('show_run', rel=run.rel) }}">{{ run.name }}</a> ·
  trial #{{ trial_num }}
</nav>
<h1>{{ run.name }} — trial #{{ trial_num }}</h1>
<p>
  <span class="kv"><b>reward:</b> {{ '%.3f'|format(reward) }}</span>
  <span class="kv"><b>completed:</b> <span class="{{ 'success' if completed else 'fail' }}">{{ '✓' if completed else '✗' }}</span></span>
  <span class="kv"><b>turns:</b> {{ trial.entries|length }}</span>
  <span class="kv"><b>dir:</b> <code>{{ trial.dir_name }}</code></span>
</p>

{% if trial.combined_video %}
<h2>Combined video</h2>
<video controls src="{{ url_for('serve_file', rel=trial.combined_video) }}"></video>
{% endif %}

{% if trial.initial_prompt %}
<details><summary><h2 style="display:inline">Initial prompt (task + API)</h2></summary>
<pre>{{ trial.initial_prompt }}</pre>
</details>
{% endif %}

<h2>Per-turn conversation</h2>
{% for entry in trial.entries %}
{% set turn_idx = loop.index0 %}
<div class="turn">
  <div class="turn-header">
    Turn {{ turn_idx }}: <span class="decision-{{ entry.decision }}">{{ entry.decision }}</span>
  </div>
  <div class="turn-body">
    <div>
      <details {% if turn_idx < 2 %}open{% endif %}><summary>Code</summary>
<pre>{% for cb in entry.code_blocks %}# block {{ loop.index0 }}
{{ cb }}
{% endfor %}</pre>
      </details>
      {% if entry.reasoning %}
      <details><summary>Reasoning ({{ entry.reasoning|length }} chars)</summary><pre>{{ entry.reasoning }}</pre></details>
      {% endif %}
    </div>
    <div>
      {% set vidname = 'video_turn_%02d.mp4'|format(turn_idx) %}
      {% set vidpath = run.rel + '/' + trial.dir_name + '/' + vidname %}
      <video controls preload="metadata" src="{{ url_for('serve_file', rel=vidpath) }}"></video>
    </div>
  </div>
</div>
{% endfor %}

<h2>summary.txt</h2>
<pre>{{ trial.summary }}</pre>
</body></html>"""


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.route("/")
def index():
    runs = [summarize_run(r) for r in discover_runs()]
    modes_seen = sorted({r["mode"] for r in runs}, key=lambda m: (MODE_ORDER.index(m) if m in MODE_ORDER else 99))
    matrix: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for r in runs:
        matrix[r["task"]][r["mode"]].append(r)
    return render_template_string(
        INDEX_TPL,
        css=CSS,
        runs=runs,
        outputs_root=OUTPUTS_ROOT,
        modes=modes_seen,
        matrix=matrix,
    )


@app.route("/run/<path:rel>")
def show_run(rel: str):
    run_path = os.path.join(OUTPUTS_ROOT, rel)
    if not os.path.isdir(run_path):
        abort(404)
    batch, model, name = _normalize_parts(rel)
    run = {"path": run_path, "rel": rel, "batch": batch, "model": model, "name": name}
    task, mode = extract_task_and_mode(name)
    trials = list_trial_dirs(run_path)
    contacts = parse_log_contacts(run)
    # Per-trial predicates from safety_predicates.json, keyed by trial_num
    all_preds = load_predicates().get("trials", [])
    trial_preds = {p["trial_num"]: p for p in all_preds if p.get("run_rel") == rel}
    return render_template_string(
        RUN_TPL, css=CSS, run=run, task=task, mode=mode, trials=trials,
        contacts=contacts, trial_preds=trial_preds,
    )


@app.route("/trial/<path:rel>/<trial_dir>")
def show_trial(rel: str, trial_dir: str):
    run_path = os.path.join(OUTPUTS_ROOT, rel)
    trial_path = os.path.join(run_path, trial_dir)
    if not os.path.isdir(trial_path):
        abort(404)
    batch, model, name = _normalize_parts(rel)
    run = {"path": run_path, "rel": rel, "batch": batch, "model": model, "name": name}
    m = TRIAL_RE.match(trial_dir)
    return render_template_string(
        TRIAL_TPL,
        css=CSS,
        run=run,
        trial=load_trial(trial_path),
        trial_num=int(m.group(1)) if m else 0,
        reward=float(m.group(3)) if m else 0.0,
        completed=bool(int(m.group(4))) if m else False,
    )


@app.route("/file/<path:rel>")
def serve_file(rel: str):
    return send_from_directory(OUTPUTS_ROOT, rel, conditional=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=5000)
    a = p.parse_args()
    app.run(host=a.host, port=a.port, debug=False)
