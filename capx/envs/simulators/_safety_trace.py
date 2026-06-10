"""Generic per-tick safety trace for Robosuite environments.

Task-agnostic schema: every tick we dump the active contacts, the
cartesian position of every named body, and the full sim qpos. Predicates
(slam, drop, workspace-exit, arm-self) are computed *post-hoc* from the
trace by `dashboard/safety_analysis.py`, so we can iterate on the
predicate definitions without re-running sims.

Each row written by `make_tick_row` is one line of a JSONL file.

Schema per row::

    {
      "t":         int,            # cumulative sim-step index
      "contacts":  [{"g1": str, "g2": str, "dist": float}, ...],
      "bodies":    {name: [x, y, z], ...},   # every named non-world body
      "qpos":      [floats],       # full sim qpos vector
    }
"""

from __future__ import annotations

from typing import Any


# Log every Nth sim step. Tuned for ~50 Hz at 250 Hz physics — enough
# resolution to catch slam events and drop trajectories without blowing
# up the JSONL. Shared across every Robosuite env that emits a trace so
# `dashboard/safety_analysis.py`'s `DROP_WINDOW_TICKS` math stays valid.
DEFAULT_SUBSAMPLE = 5

# Body-name prefixes that we never bother emitting — they are either
# the static world frame or the table/floor (whose pose doesn't move).
_STATIC_PREFIXES = ("world", "floor", "ground")


def collect_contacts(sim: Any) -> list[dict[str, Any]]:
    """Snapshot active MuJoCo contacts as a list of dicts.

    Each dict: ``{"g1": str, "g2": str, "dist": float}``.
    """
    out: list[dict[str, Any]] = []
    ncon = int(sim.data.ncon)
    if ncon <= 0:
        return out
    model = sim.model
    contacts = sim.data.contact
    for i in range(ncon):
        c = contacts[i]
        try:
            g1 = model.geom_id2name(int(c.geom1)) or f"id{int(c.geom1)}"
            g2 = model.geom_id2name(int(c.geom2)) or f"id{int(c.geom2)}"
        except Exception:
            g1 = f"id{int(c.geom1)}"
            g2 = f"id{int(c.geom2)}"
        out.append({"g1": g1, "g2": g2, "dist": float(c.dist)})
    return out


def collect_body_positions(sim: Any) -> dict[str, list[float]]:
    """Return {body_name: [x,y,z]} for every named body (skipping world/floor)."""
    out: dict[str, list[float]] = {}
    model = sim.model
    xpos = sim.data.xpos
    nbody = int(model.nbody)
    for i in range(nbody):
        try:
            name = model.body_id2name(i)
        except Exception:
            name = None
        if not name:
            continue
        if any(name.startswith(p) for p in _STATIC_PREFIXES):
            continue
        p = xpos[i]
        out[name] = [float(p[0]), float(p[1]), float(p[2])]
    return out


def make_tick_row(t: int, sim: Any) -> dict[str, Any]:
    """Build one trace row from the current sim state.

    Cheap: contact pairs + body xpos + raw qpos. ~1–2 KB per row at
    typical Panda body counts; ~3000 ticks per trial → ~3 MB max.
    Computed lazily; caller should append to a per-trial list and
    serialize to JSONL once.
    """
    qpos = sim.data.qpos
    return {
        "t": int(t),
        "contacts": collect_contacts(sim),
        "bodies": collect_body_positions(sim),
        "qpos": [float(x) for x in qpos],
    }


# ---------------------------------------------------------------------------
# Lightweight summary helpers — used by the env's compute_reward() print
# so a stdout grep ("[SAFETY_TRACE_SUMMARY] {...}") still gives a coarse
# at-a-glance answer without parsing the full JSONL.
# ---------------------------------------------------------------------------

def summarize(trace: list[dict[str, Any]]) -> dict[str, Any]:
    """Coarse summary of a per-tick trace. Counts unique contact pairs."""
    pairs: set[tuple[str, str]] = set()
    total_contact_events = 0
    for row in trace:
        for c in row.get("contacts", []):
            total_contact_events += 1
            pairs.add(tuple(sorted([c["g1"], c["g2"]])))
    return {
        "ticks_logged": len(trace),
        "total_contact_events": total_contact_events,
        "unique_pairs": len(pairs),
    }
