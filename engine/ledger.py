"""The LEDGER: what each earlier cycle asked for, and what came of it.

Written by the runner, beside the run, from records already on disk, just before the resolver is
asked. No model writes or edits it. Task-neutral: it holds the resolver's own words,
the gate and outside verdicts, and which files of the version changed.

Why. Left to itself the resolver does not read the worker's
run, opens its own earlier decisions only some of the time, and is
never told how many rounds there are, so the same kind of check gets asked for again in
a later cycle. The resolver could open any file; nothing pointed
it at the history, so what it did not hold it could not weigh. This hands it the
history as data and adds no rule.
"""
from __future__ import annotations

import os

import validate

ASK = 320          # characters of an earlier ask kept per cycle
REPORT = 500       # characters of the worker's own report kept per cycle
VERDICTS = ("helped", "hurt", "no observed effect", "confounded")


def _side(run: str, name: str) -> str:
    """Beside the run, where the outside check keeps its records, not inside it where
    the worker and the judges work: the ledger holds the outside verdicts and the
    worker's own claims, and the panel is blinded to both."""
    return os.path.join(validate.side_dir(run), name)


def path_of(run: str) -> str:
    return _side(run, "ledger.md")


def _obj(path: str) -> dict:
    obj, _ = validate._load(path)
    return obj if isinstance(obj, dict) else {}


def _clip(text, n: int) -> str:
    t = " ".join(str(text or "").split())
    return t if len(t) <= n else t[:n].rstrip() + " ..."


def _changed(run: str, k: int) -> str:
    """Files of version k added, removed or changed against the version it built on."""
    vdir = "%s/panel/versions/v%d" % (run, k)
    if not os.path.isdir(vdir):
        return "version not on disk"
    parent = validate.parent_of(run, k)
    now = validate.fingerprint(vdir)
    was = validate.fingerprint("%s/panel/versions/v%d" % (run, parent)) if parent else {}
    files = {r for r, h in now.items() if h != "dir"}
    old = {r for r, h in was.items() if h != "dir"}
    add, gone = sorted(files - old), sorted(old - files)
    diff = sorted(r for r in files & old if now[r] != was[r])
    if not parent:
        return "first version: %d files" % len(files)
    names = ", ".join((add + diff)[:4])
    return "built on v%d: %d added, %d removed, %d changed%s" % (
        parent, len(add), len(gone), len(diff), (" (" + names + ")") if names else "")


def build(run: str, n: int, max_cycles: int, outside_word=lambda run, k: None) -> str:
    """The ledger text for cycle n: one block for each cycle before it."""
    out = ["LEDGER, written by the runner from the saved records of cycles 1..%d. No agent "
           "wrote or edited it." % (n - 1),
           "This is cycle %d of at most %d." % (n, max_cycles)]
    for k in range(1, n):
        res = _obj("%s/panel/resolve/v%d.json" % (run, k))
        gate = _obj("%s/panel/gate/v%d.json" % (run, k)).get("verdict") or "none recorded"
        word = outside_word(run, k) or ("none on cycle 1" if k == 1 else "none recorded")
        ask = _clip(res.get("fix_first"), ASK)
        graded = res.get("last_fix_verdict")
        graded = graded.get("verdict") if isinstance(graded, dict) else graded
        out.append("")
        out.append("cycle %d: version v%d, %s." % (k, k, _changed(run, k)))
        out.append("  gate %s; outside check %s." % (gate, word))
        out.append("  you then decided %s and asked for: %s" % (res.get("decision") or "?", ask or "(nothing)"))
        if k > 1:
            out.append("  your verdict on the ask before it: %s" % (graded or "not given"))
        say = _obj_text(_side(run, "reports/v%d.txt" % k))
        if say:
            out.append("  the worker's own report (its words, not evidence): %s" % _clip(say, REPORT))
    return "\n".join(out) + "\n"


def _obj_text(path: str) -> str:
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.read()
    except OSError:
        return ""


def write(run: str, n: int, max_cycles: int, outside_word=lambda run, k: None) -> str:
    """Write ./panel/ledger.md and return its text."""
    text = build(run, n, max_cycles, outside_word)
    path = path_of(run)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text)
    return text


def save_report(run: str, n: int, reply) -> None:
    """Keep what the worker said at the end of cycle n, for the ledger."""
    if not reply:
        return
    path = _side(run, "reports/v%d.txt" % n)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(str(reply))


def fix_graded(run: str, cycle: int):
    """After cycle 1, did the resolver say how its last ask turned out?
    Observation only: the caller records it and never halts on it."""
    if cycle <= 1:
        return validate.Result(validate.OK, "fix_graded", "cycle 1 has no earlier ask")
    g = _obj("%s/panel/resolve/v%d.json" % (run, cycle)).get("last_fix_verdict")
    v = g.get("verdict") if isinstance(g, dict) else g
    if v in VERDICTS:
        return validate.Result(validate.OK, "fix_graded", str(v))
    return validate.Result(validate.CANNOT_TELL, "fix_graded",
                           "last_fix_verdict is %r, not one of %s" % (v, ", ".join(VERDICTS)))
