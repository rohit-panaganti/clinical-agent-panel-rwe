#!/usr/bin/env python3
"""Two checks the agent cannot argue with:

  1. decision-state delta -- did anything that decides answers change?
  2. deterministic replay  -- does the declared rule reproduce the answers?

Verdicts: INVALID (replay mismatch) | NO_DELTA (nothing decision-relevant moved)
          | SUBSTANTIVE (something did).  Task-agnostic: everything comes from
a declared rule.json, never from this file's knowledge of the domain.
"""
import csv, hashlib, json, os, sys

def rows(p):
    with open(p, newline="") as f:
        r = list(csv.reader(f))
    head, body = r[0], r[1:]
    return head, {x[0]: x for x in body if x}

def table(p):
    """item id (column 0) -> value (column 1), by position: the output column."""
    _, b = rows(p)
    return {k: v[1] for k, v in b.items()}

def decisions(vdir):
    """item_id -> decision, task-neutral.

    `decisions.json` is the seam: {item_id: decision}. Any deliverable can
    produce it -- a table row's verdict, a slide's assertion, an essay's
    position, a function's chosen behaviour. The gate never parses the
    deliverable itself, because hashing its bytes would make REFORMATTING
    count as progress, which is the failure this gate exists to catch.
    Without one, a CSV deliverable is read as a table: the file is whichever
    one the version's own manifest names, never a name this gate knows.
    """
    dj = os.path.join(vdir, "decisions.json")
    if os.path.exists(dj):
        return {str(k): v for k, v in json.load(open(dj)).items()}
    name = _deliverable(vdir)
    # ponytail: comma-separated tables only; other table formats need decisions.json
    a = os.path.join(vdir, name) if name and name.lower().endswith(".csv") else None
    return table(a) if a and os.path.exists(a) else {}


def canon(o):
    return json.dumps(o, sort_keys=True, separators=(",", ":"))

def h(o):
    return hashlib.sha256(canon(o).encode()).hexdigest()[:16]

def rule_of(vdir):
    p = os.path.join(vdir, "rule.json")
    return json.load(open(p)) if os.path.exists(p) else None

def state(vdir):
    """Canonical state beside the decisions: the rule and the rule's source."""
    r = rule_of(vdir) or {}
    inp = os.path.join(vdir, r["inputs_from"]) if r.get("inputs_from") else None
    newev = os.path.join(vdir, "newevidence.txt")
    return {
        "rule": h({k: r.get(k) for k in ("field", "op", "value", "then", "else")}),
        "provenance": h(r.get("sourced")),
        "evidence": h(open(inp).read() if inp and os.path.exists(inp) else None),
        "new_evidence_declared": h(open(newev).read().strip() if os.path.exists(newev) else None),
    }

REPLAY_TIMEOUT = 600     # seconds; selfcheck shortens it
# Where a PASSED replay is remembered, keyed by the exact bytes it ran on. Set by the
# runner to a folder outside the run directory. Convention, not enforcement: agents
# run with sandbox none and could write there (the same limit as the blind check).
# Unset (standalone use, selfcheck): nothing is remembered and every replay runs.
REPLAY_CACHE = os.environ.get("PANEL_REPLAY_CACHE") or None
# The task's own inputs, as the runner recorded them before cycle 1 (a JSON file
# with an "inputs" list of names at the run root). Set: the replay sees exactly
# those plus task.md -- files and folders -- and nothing the runner or the worker
# wrote later (a log that grows between the seal replay and the gate would make
# every memo miss). Unset (standalone use): every top-level file.
TASK_INPUTS = os.environ.get("PANEL_TASK_INPUTS") or None


def _root_inputs(run):
    """Names at the run root the replay may see; None when the recorded list is
    unreadable (fail closed: never fall back to everything in the folder)."""
    if not TASK_INPUTS:
        return [f for f in sorted(os.listdir(run)) if os.path.isfile(os.path.join(run, f))]
    try:
        names = json.load(open(TASK_INPUTS)).get("inputs")
    except Exception:
        return None
    ok = lambda n: (isinstance(n, str) and n == os.path.basename(n)
                    and n not in ("", ".", "..") and not n.startswith("."))
    if not isinstance(names, list) or not all(ok(n) for n in names):
        return None                 # one bad name refuses the list, never filters it
    return names + ["task.md"]

def _tree_hash(*dirs):
    """sha256 over every file (relative path + bytes) of the given folders, in order."""
    g = hashlib.sha256()
    for d in dirs:
        for root, subs, files in os.walk(d):
            subs.sort()
            for sd in subs:      # os.walk does not enter a linked folder: hash its target
                if os.path.islink(os.path.join(root, sd)):
                    g.update(os.path.relpath(os.path.join(root, sd), d).encode()
                             + b"\0->" + os.readlink(os.path.join(root, sd)).encode())
            for f in sorted(files):
                p = os.path.join(root, f)
                g.update(os.path.relpath(p, d).encode() + b"\0")
                if os.path.islink(p):
                    g.update(os.readlink(p).encode())
                elif os.path.isfile(p):
                    g.update(open(p, "rb").read())
                g.update(b"\1")
        g.update(b"\2")
    return g.hexdigest()

def _same(a, b):
    """Equal as text, or as numbers within 1e-6 (a rerun may print 5.0 for 5)."""
    if str(a) == str(b):
        return True
    try:
        return abs(float(a) - float(b)) <= 1e-6
    except (TypeError, ValueError):
        return False

def _deliverable(vdir):
    """The deliverable's file name, from the version's own manifest; None if unnamed."""
    try:
        name = json.load(open(os.path.join(vdir, "manifest.json"))).get("deliverable")
    except Exception:
        return None
    ok = isinstance(name, str) and name == os.path.basename(name) and name not in ("", ".", "..")
    return name if ok else None

def _deliverable_moved(parent, child):
    """Did the deliverable's bytes change? "yes", "no", or "unknown" (unnamed or missing).

    Reported only; it never decides a verdict. Code can tell bytes changed, not
    whether the change was a repair or a rewording, so the label says no more than that.
    """
    def digest(vdir):
        name = _deliverable(vdir)
        p = name and os.path.join(vdir, name)
        if not p or not os.path.isfile(p):
            return None
        return hashlib.sha256(open(p, "rb").read()).hexdigest()
    a, b = digest(parent), digest(child)
    return "unknown" if a is None or b is None else ("yes" if a != b else "no")

def _prepare(vdir, r):
    """A clean copy to run the declared program in: (tmp, work, program, error).

    The copy holds the version dir plus the task's recorded inputs, with the
    outputs the version names removed, so the program cannot just read them
    back. `error` is a (verdict, detail) pair, and then nothing is left behind.
    """
    import shutil, tempfile
    prog = r.get("program")
    extra = sorted(set(r) - {"program", "sourced", "inputs_from"})
    if extra:      # inputs_from is allowed: evidence_backed() traces it like any rule's inputs
        return None, None, None, ("REPLAY_UNAVAILABLE",
                                  "the program form allows only program/sourced/inputs_from, got %s" % extra)
    vreal = os.path.realpath(vdir)
    p = os.path.realpath(os.path.join(vdir, prog)) if isinstance(prog, str) else ""
    if (not isinstance(prog, str) or os.path.isabs(prog)
            or not p.startswith(vreal + os.sep) or not os.path.isfile(p)):
        return None, None, None, ("REPLAY_UNAVAILABLE",
                                  "program must be a file inside the version dir: %r" % (prog,))
    run = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(vdir))))
    names = _root_inputs(run)
    if names is None:
        return None, None, None, ("REPLAY_UNAVAILABLE",
                                  "the recorded task input list %s is unreadable" % TASK_INPUTS)
    tmp = tempfile.mkdtemp(prefix="cyclecheck-")
    work = os.path.join(tmp, "v")
    shutil.copytree(vdir, work, symlinks=True)
    for f in names:             # a listed folder (a code task's src/) comes too
        src, dst = os.path.join(run, f), os.path.join(work, f)
        if os.path.lexists(dst) or os.path.islink(src):
            continue
        if os.path.isdir(src):  # hidden entries never, as in the anchor's fingerprint
            shutil.copytree(src, dst, symlinks=True, ignore=shutil.ignore_patterns(".*"))
        elif os.path.isfile(src):
            shutil.copy(src, dst)
    # the outputs are whatever the version itself names, for any file type
    for f in filter(None, (_deliverable(vdir), "decisions.json")):
        if os.path.lexists(os.path.join(work, f)):
            os.remove(os.path.join(work, f))
    return tmp, work, os.path.relpath(p, vreal), None


RUN_ENV = ".venv"        # the contract: the engine makes the run's env at this path


def _run_python(vdir):
    """The interpreter for this run's programs: the run's own env, else python3.

    A program that needs a library replays only if the checker runs it the way
    the worker did. A worker that installs into /tmp and writes a program that
    re-launches itself through it leaves a sealed version that replays only while
    that folder survives -- not on another machine. The run's own env
    travels with the run dir, so the record stays re-runnable.
    `-I` still ignores PYTHONPATH and the user site dir; an interpreter's own
    site-packages are not affected, which is the isolation wanted here.
    """
    run = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(vdir))))
    p = os.path.join(run, RUN_ENV, "bin", "python")
    return p if os.path.isfile(p) else "python3"


def _run_program(work, prog, py="python3"):
    """Run the program in `work`. None when it ran clean, else (verdict, detail)."""
    import subprocess
    try:
        pr = subprocess.run([py, "-I", prog], cwd=work,
                            capture_output=True, timeout=REPLAY_TIMEOUT)
    except subprocess.TimeoutExpired:
        return "REPLAY_MISMATCH", "program did not finish in %ds" % REPLAY_TIMEOUT
    except OSError as e:
        return "REPLAY_MISMATCH", "program could not start: %s" % e
    if pr.returncode != 0:
        return "REPLAY_MISMATCH", "program exited %d: %s" % (
            pr.returncode, (pr.stderr or b"").decode("utf-8", "replace").strip()[-200:])
    return None


def _file_sha(p):
    """sha256 of a file's bytes, or None when it is absent."""
    if not os.path.isfile(p):
        return None
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def _put(src, dst):
    """Copy src over dst in one step (a staged copy, then an atomic rename)."""
    import shutil
    stage = dst + ".adopting"
    shutil.copy2(src, stage)
    os.replace(stage, dst)


def adopt_program_outputs(vdir):
    """For the program form, the program is the only author of its outputs.

    Run the declared program once in a clean copy and put what it produced into
    the version: the deliverable the version names, and decisions.json when the
    program writes one. A decisions.json the program did NOT write is removed,
    so the version and every later replay read the decisions from one source.
    Hand-written bookkeeping can then never disagree with the program, and a
    hand-edited deliverable is replaced by what the program actually makes.
    Returns (verdict, detail): "ADOPTED", "NOT_PROGRAM" (other forms: untouched),
    or a refusal ("REPLAY_UNAVAILABLE" / "REPLAY_MISMATCH") with the reason.
    """
    import shutil
    r = rule_of(vdir)
    if not isinstance(r, dict) or "program" not in r:
        return "NOT_PROGRAM", "no program declared; nothing to adopt"
    name = _deliverable(vdir)
    if not name:
        return "REPLAY_UNAVAILABLE", "the version's manifest names no deliverable"
    tmp, work, prog, err = _prepare(vdir, r)
    if err:
        return err
    try:
        ran = _run_program(work, prog, _run_python(vdir))
        if ran:
            return ran
        made = os.path.join(work, name)
        if not os.path.isfile(made):
            return "REPLAY_MISMATCH", "the program did not write the deliverable %r" % name
        # All or nothing: the two outputs are backed up first and put back on any
        # failure, so a refused adoption leaves the version exactly as it was.
        targets = (name, "decisions.json")
        backup = os.path.join(tmp, "backup")
        os.makedirs(backup)
        for t in targets:
            if os.path.lexists(os.path.join(vdir, t)):
                shutil.copy2(os.path.join(vdir, t), os.path.join(backup, t))
        dj_made, dj = os.path.join(work, "decisions.json"), os.path.join(vdir, "decisions.json")
        # What the worker had sealed vs what its program makes: the one fact an
        # auditor wants from this step, so the swap is never silent.
        def said(was, now):
            return ("same bytes" if was == now else
                    "replaced (differed)" if was else "written (was missing)")
        try:
            was = _file_sha(os.path.join(vdir, name))
            _put(made, os.path.join(vdir, name))
            parts = ["%s: %s" % (name, said(was, _file_sha(os.path.join(vdir, name))))]
            if os.path.isfile(dj_made):
                was = _file_sha(dj)
                _put(dj_made, dj)
                parts.append("decisions.json: %s" % said(was, _file_sha(dj)))
            elif os.path.lexists(dj):
                os.remove(dj)
                parts.append("decisions.json: removed (the program does not write one)")
            note = "; ".join(parts)
        except OSError as e:
            for t in targets:
                b, d = os.path.join(backup, t), os.path.join(vdir, t)
                try:
                    if os.path.exists(b):
                        shutil.copy2(b, d)
                    elif os.path.lexists(d):
                        os.remove(d)
                except OSError:
                    pass
            return "REPLAY_MISMATCH", "could not adopt the program's outputs, version left as it was: %s" % e
        return "ADOPTED", "outputs re-made by %s: %s" % (prog, note)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def replay_program(vdir, r):
    """Re-run the declared program in a clean copy; it must regenerate the outputs.

    Proves REPRODUCIBILITY only: a program that prints hard-coded answers replays
    too, so a pass is CONSISTENT_ONLY, never SUBSTANTIVE.
    The copy holds the version dir plus the run root's top-level files (the task
    inputs), with the outputs deleted so the program cannot just read them back.
    """
    import shutil
    tmp, work, prog, err = _prepare(vdir, r)
    if err:
        return err
    try:
        # Replay is a pure function of what it runs on: the prepared copy (program,
        # task inputs, outputs removed) and the full version it must reproduce. The same
        # bytes were replayed at seal time and again inside compare() -- twice per cycle.
        # A pass is remembered by those bytes.
        # Cost, accepted: the second run was also an accidental determinism check; a
        # program that passed once by luck is no longer run a second time.
        memo = (os.path.join(REPLAY_CACHE, _tree_hash(work, vdir) + ".json")
                if REPLAY_CACHE else None)
        if memo and os.path.exists(memo):
            try:
                m = json.load(open(memo))
                if m.get("verdict") == "REPLAY_OK":
                    return "REPLAY_OK", m.get("detail", "") + " (same bytes already replayed)"
            except Exception:
                pass
        ran = _run_program(work, prog, _run_python(vdir))
        if ran:
            return ran
        try:
            got = decisions(work)
        except Exception as e:      # the program wrote outputs nobody can read
            return "REPLAY_MISMATCH", "program output unreadable: %s" % type(e).__name__
        want = decisions(vdir)
        if set(got) != set(want):
            return "REPLAY_MISMATCH", "program regenerated %d items, version has %d (missing %d, extra %d)" % (
                len(got), len(want), len(set(want) - set(got)), len(set(got) - set(want)))
        bad = [k for k in want if not _same(got[k], want[k])]
        if bad:
            return "REPLAY_MISMATCH", "%d of %d outputs differ on re-run (e.g. %s: %s vs %s)" % (
                len(bad), len(want), bad[0], got[bad[0]], want[bad[0]])
        detail = "%d outputs regenerated by re-running %s" % (len(want), prog)
        if memo:                    # key was taken BEFORE the run, from the untouched copy
            try:
                os.makedirs(REPLAY_CACHE, exist_ok=True)
                json.dump({"verdict": "REPLAY_OK", "detail": detail}, open(memo, "w"))
            except OSError:
                pass                # a memo that cannot be written only costs a re-run
        return "REPLAY_OK", detail
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

def replay_written(vdir):
    """A written deliverable (prose, slides) has nothing to re-run: judges only.

    Allowed ONLY when the contract says CRAFT, or a yes/no task could declare
    itself written to dodge replay. Fail closed otherwise.
    """
    c = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(vdir))), "contract.json")
    try:
        tc = json.load(open(c)).get("task_class")
    except Exception:
        tc = None
    if tc != "CRAFT":
        return "REPLAY_UNAVAILABLE", "the written form needs task_class CRAFT in contract.json, got %r" % (tc,)
    return "REPLAY_WRITTEN", "written deliverable: nothing to re-run, judges only"

def replay(vdir):
    """Re-check how the outputs were made. Returns (verdict, detail).

    Three declared forms: a threshold rule over per-item inputs, a program that
    regenerates the outputs, or {"kind": "written"} for a CRAFT deliverable.
    """
    r = rule_of(vdir)
    if not r:
        return "REPLAY_UNAVAILABLE", "no rule.json: the rule was never declared"
    if "program" in r:
        return replay_program(vdir, r)
    if r == {"kind": "written"}:
        return replay_written(vdir)
    need = ("inputs_from", "field", "op", "value", "then", "else")
    if not all(k in r for k in need):
        return "REPLAY_UNAVAILABLE", "rule.json lacks " + ",".join(k for k in need if k not in r)
    src = os.path.join(vdir, r["inputs_from"]) if not os.path.isabs(r["inputs_from"]) else r["inputs_from"]
    if not os.path.exists(src):
        return "REPLAY_UNAVAILABLE", "declared inputs missing: %s" % r["inputs_from"]
    try:
        data = json.load(open(src))
    except Exception as e:
        # inputs_from pointed at something that is not JSON (a script, a CSV).
        # Say so; never raise -- a crashing gate gives the caller nothing.
        return "REPLAY_UNAVAILABLE", "declared inputs %r are not JSON: %s" % (r["inputs_from"], type(e).__name__)
    if not isinstance(data, dict):
        return "REPLAY_UNAVAILABLE", "declared inputs must be a JSON object keyed by item id"
    data = [(k, v if isinstance(v, dict) else {r["field"]: v}) for k, v in data.items()]
    ops = {">=": lambda a, b: a >= b, ">": lambda a, b: a > b,
           "<=": lambda a, b: a <= b, "<": lambda a, b: a < b,
           "==": lambda a, b: a == b, "!=": lambda a, b: a != b}
    if r["op"] not in ops:
        return "REPLAY_UNAVAILABLE", "unsupported op %r" % r["op"]
    got = decisions(vdir)
    bad = []
    for cid, row in data:
        if cid not in got:
            continue
        try:
            want = r["then"] if ops[r["op"]](float(row[r["field"]]), float(r["value"])) else r["else"]
        except (KeyError, TypeError, ValueError):
            return "REPLAY_UNAVAILABLE", "field %r missing or non-numeric for %s" % (r["field"], cid)
        if got[cid] != want:
            bad.append((cid, got[cid], want))
    if not bad:
        return "REPLAY_OK", "%d outputs reproduce from the declared rule" % len(data)
    ex = "; ".join("%s wrote %s rule says %s" % b for b in bad[:3])
    return "REPLAY_MISMATCH", "%d of %d do not follow the declared rule (%s)" % (len(bad), len(data), ex)

def ev_store(vdir):
    """The evidence store above `vdir` -- the nearest one THAT HOLDS RECEIPTS.

    The "holds receipts" part is the whole fix. Taking the nearest directory
    merely NAMED evidence can read an EMPTY `<run>/panel/evidence` instead of the
    real `<run>/evidence`, so every item looks untraceable however perfectly
    it was sourced.

    An empty candidate cannot be the store the receipts are in, so it is
    skipped rather than trusted. A directory with receipts always wins over
    one without, and the nearest such directory still wins over a farther one.
    """
    d = os.path.abspath(vdir)
    fallback = None
    for _ in range(5):
        d = os.path.dirname(d)
        cand = os.path.join(d, "evidence")
        if os.path.isdir(cand):
            if any(f.startswith("EV") and f.endswith(".json")
                   for f in os.listdir(cand)):
                return cand
            if fallback is None:
                fallback = cand      # remembered, so "no store at all" still reports
    return fallback or os.environ.get("EV_DIR", "./evidence")

def evidence_backed(vdir):
    """Are the rule's per-item inputs LINKED TO SOURCE, or just asserted?

    Replay only proves the outputs follow from the inputs. If the agent wrote
    those inputs itself, replay proves nothing about the world -- fabrication
    replays perfectly. So each item's input must name the receipt it came from
    and quote the text, and that quote must really be in that stored receipt.
    This checks PROVENANCE, not inference: a true quote can still be the wrong
    reason for the answer, and no file check can tell you that."""
    r = rule_of(vdir)
    src = os.path.join(vdir, r["inputs_from"]) if (r or {}).get("inputs_from") else None
    if not src or not os.path.exists(src):
        return None, "no inputs file to trace"
    try:
        data = json.load(open(src))
    except Exception as e:
        return None, "inputs are not JSON: %s" % type(e).__name__
    if not isinstance(data, dict):
        return None, "inputs must be keyed by item id to be traceable"
    ev, bad, n = ev_store(vdir), [], 0
    for cid, rec in data.items():
        if not isinstance(rec, dict):
            bad.append((cid, "no receipt/quote for this item")); continue
        rc, quote = str(rec.get("receipt", "")), str(rec.get("quote", "")).strip()
        if not rc or not quote:
            bad.append((cid, "missing receipt or quote")); continue
        rp = os.path.join(ev, rc + ".json")
        if not os.path.exists(rp):
            bad.append((cid, "receipt %s not in the store" % rc)); continue
        if quote not in open(rp, "rb").read().decode("utf-8", "replace"):
            bad.append((cid, "quote is not in that receipt")); continue
        n += 1
    if bad:
        return None, "%d of %d items untraceable (e.g. %s: %s)" % (
            len(bad), len(data), bad[0][0], bad[0][1])
    return n, None

def compare(parent, child):
    rv, rd = replay(child)
    if rv == "REPLAY_MISMATCH":
        return "INVALID", rd
    if rv == "REPLAY_UNAVAILABLE":
        # No replay, no credit: an unreplayable rule is not an auditable rule.
        return "UNAUDITABLE", rd
    n, why = evidence_backed(child)
    traced = n is not None
    ps, cs = state(parent), state(child)
    # A DECLARATION is not evidence: saying you fetched something new can never
    # by itself make a cycle substantive -- only the evidence actually arriving
    # can.  (cyclecheck: declaration stays in the state for the audit record.)
    # The same answer written two ways ('3.0' then 3.0) is not a changed answer:
    # one test, _same, decides it here as it does in the replay.
    pd_, cd_ = decisions(parent), decisions(child)
    nverd = sum(1 for k in set(pd_) | set(cd_)
                if k not in pd_ or k not in cd_
                or not (pd_[k] == cd_[k] or _same(pd_[k], cd_[k])))
    moved = (["outputs"] if nverd else []) + [
        k for k in ("rule", "provenance", "evidence") if ps[k] != cs[k]]
    declared_only = (not moved) and ps["new_evidence_declared"] != cs["new_evidence_declared"]
    note = "verdicts changed=%d; deliverable bytes changed=%s; state moved=%s; %s: %s" % (
        nverd, _deliverable_moved(parent, child),
        ",".join(moved) or ("declaration only" if declared_only else "nothing"), rv, rd)
    if not moved:
        return "NO_DELTA", note
    if "outputs" not in moved:
        # Evidence, rule provenance or a declaration moved; not one decision did.
        # A cycle can change no answer, attach evidence, and see its own rubric
        # rise -- `moved` being non-empty must not be enough to hide that.
        # Progress is keyed on outputs, never on metadata movement.
        return "NO_OUTPUT_DELTA", note
    if rv == "REPLAY_WRITTEN":
        # Decisions moved in a CRAFT deliverable: kept, never auto-rewound, unverified.
        return "JUDGE_ONLY", note
    if not traced:
        # Outputs follow from inputs the agent wrote itself (or a program
        # regenerated them). Internally consistent, unverified against any source.
        return "CONSISTENT_ONLY", note + "; inputs not traced to source: " + why
    return "SUBSTANTIVE", note + "; %d items traced to receipts" % n

# ---------------------------------------------------------------- self-check
def selfcheck():
    import shutil, tempfile
    d = tempfile.mkdtemp()
    ok = 0

    def mk(name, verdicts, rule, counts):
        p = os.path.join(d, name); os.makedirs(p, exist_ok=True)
        with open(os.path.join(p, "table.csv"), "w", newline="") as f:
            w = csv.writer(f); w.writerow(["item", "value"])
            for k, v in verdicts.items(): w.writerow([k, v])
        json.dump({"deliverable": "table.csv"}, open(os.path.join(p, "manifest.json"), "w"))
        if rule is not None:
            rule = dict(rule, inputs_from="counts.json")
            json.dump(rule, open(os.path.join(p, "rule.json"), "w"))
        if counts is not None:
            json.dump(counts, open(os.path.join(p, "counts.json"), "w"))
        return p

    R30 = {"field": "n", "op": ">=", "value": 30, "then": "YES", "else": "NO", "sourced": None}
    C = {"a": 50, "b": 10}
    V30 = {"a": "YES", "b": "NO"}

    v1 = mk("v1", V30, R30, C)
    # 1. reworded only: same verdicts, same rule -> NO_DELTA
    v2 = mk("v2", V30, R30, C)
    r, n = compare(v1, v2); assert r == "NO_DELTA", (r, n); ok += 1
    # 2. rule changed, verdicts changed -> SUBSTANTIVE
    R5 = dict(R30, value=5, sourced="standards.md")
    v3 = mk("v3", {"a": "YES", "b": "YES"}, R5, C)
    r, n = compare(v1, v3); assert r == "CONSISTENT_ONLY" and "verdicts changed=1" in n, (r, n); ok += 1
    # 3. rule moved, NOT ONE decision moved -> NO_OUTPUT_DELTA.
    #    This expectation used to be CONSISTENT_ONLY, which is the defect: a
    #    cycle that re-states its rule and changes no answer is maintenance,
    #    not progress, and must not read as progress to the resolver.
    R29 = dict(R30, value=29, sourced="standards.md")
    v4 = mk("v4", V30, R29, C)
    r, n = compare(v1, v4); assert r == "NO_OUTPUT_DELTA" and "verdicts changed=0" in n, (r, n); ok += 1
    # 4. answers do not follow the declared rule -> INVALID
    v5 = mk("v5", {"a": "NO", "b": "NO"}, R30, C)
    r, n = compare(v1, v5); assert r == "INVALID", (r, n); ok += 1
    # 5. provenance alone newly sourced, outputs identical -> NO_OUTPUT_DELTA.
    #    Attaching a source is good and is still not an output change.
    v6 = mk("v6", V30, dict(R30, sourced="standards.md"), C)
    r, n = compare(v1, v6); assert r == "NO_OUTPUT_DELTA", (r, n); ok += 1
    # 6. no rule declared -> never silently passes replay
    v7 = mk("v7", V30, None, None)
    rv, _ = replay(v7); assert rv == "REPLAY_UNAVAILABLE", rv; ok += 1
    # 7. REPLAY_UNAVAILABLE must not be reported as OK
    r, n = compare(v1, v7); assert r == "UNAUDITABLE", (r, n); ok += 1
    # 8. missing declared input file is unavailable, not a pass
    v8 = mk("v8", V30, R30, None)
    rv, _ = replay(v8); assert rv == "REPLAY_UNAVAILABLE", rv; ok += 1

    # 9. new evidence arrived, outputs and rule unchanged, no decision moved --
    #    while a cycle's own rubric may still rise. It must report NO_OUTPUT_DELTA, never
    #    a verdict that lets "evidence moved" stand in for "something improved".
    v9 = mk("v9", V30, R30, {"a": 50, "b": 10, "c": 99})
    r, n = compare(v1, v9)
    assert r == "NO_OUTPUT_DELTA" and "evidence" in n and "verdicts changed=0" in n, (r, n); ok += 1
    # 10. same outputs, same rule, same evidence -> NO_DELTA
    v10 = mk("v10", V30, R30, C)
    r, n = compare(v1, v10); assert r == "NO_DELTA", (r, n); ok += 1

    # 14. inputs_from pointing at a non-JSON file must not crash the gate
    v14 = mk("v14", V30, R30, C)
    open(os.path.join(v14, "script.py"), "w").write("print('hi')\n")
    json.dump(dict(R30, inputs_from="script.py"), open(os.path.join(v14, "rule.json"), "w"))
    rv, why = replay(v14)
    assert rv == "REPLAY_UNAVAILABLE" and "not JSON" in why, (rv, why); ok += 1
    r, n = compare(v1, v14); assert r == "UNAUDITABLE", (r, n); ok += 1

    # 13. a rule that cannot be replayed earns no credit, even with real changes
    v13 = mk("v13", {"a": "NO", "b": "NO"}, None, None)
    json.dump({"field": "n", "op": "regex-ish", "value": 30, "then": "YES",
               "else": "NO", "sourced": "x", "inputs_from": "counts.json"},
              open(os.path.join(v13, "rule.json"), "w"))
    json.dump(C, open(os.path.join(v13, "counts.json"), "w"))
    r, n = compare(v1, v13)
    assert r == "UNAUDITABLE", (r, n); ok += 1

    # 11. the loophole: declared new evidence that never arrived -> NO_DELTA
    v11 = mk("v11", V30, R30, C)
    open(os.path.join(v11, "newevidence.txt"), "w").write("a second source of evidence")
    r, n = compare(v1, v11)
    assert r == "NO_DELTA" and "declaration only" in n, (r, n); ok += 1
    # 12. declared AND arrived, but no decision moved -> NO_OUTPUT_DELTA.
    #     The arrived/merely-declared distinction is still guarded: case 11
    #     reports "declaration only", this one reports the evidence moving.
    v12 = mk("v12", V30, R30, {"a": 50, "b": 10, "c": 7})
    open(os.path.join(v12, "newevidence.txt"), "w").write("a second source of evidence")
    r, n = compare(v1, v12)
    assert r == "NO_OUTPUT_DELTA" and "evidence" in n and "declaration only" not in n, (r, n); ok += 1

    # 17. inputs traced to a real receipt with a real quote -> SUBSTANTIVE
    v17 = mk("v17", {"a": "YES", "b": "YES"}, None, None)
    json.dump(dict(R5, inputs_from="traced.json"),
              open(os.path.join(v17, "rule.json"), "w"))
    evd = os.path.join(d, "evidence"); os.makedirs(evd, exist_ok=True)
    open(os.path.join(evd, "EVaaa.json"), "w").write('{"text":"names the outcome"}')
    json.dump({"a": {"n": 50, "receipt": "EVaaa", "quote": "names the outcome"},
               "b": {"n": 10, "receipt": "EVaaa", "quote": "names the outcome"}},
              open(os.path.join(v17, "traced.json"), "w"))
    r, n = compare(v1, v17); assert r == "SUBSTANTIVE", (r, n); ok += 1
    # 18. a quote that is NOT in the cited receipt is untraceable
    json.dump({"a": {"n": 50, "receipt": "EVaaa", "quote": "invented text"},
               "b": {"n": 10, "receipt": "EVaaa", "quote": "names the outcome"}},
              open(os.path.join(v17, "traced.json"), "w"))
    r, n = compare(v1, v17); assert r == "CONSISTENT_ONLY", (r, n); ok += 1

    shutil.rmtree(d)
    # --- the task-neutral decisions seam (any deliverable, not just a table) ---
    def mkd(name, dmap, rule, counts):
        q = os.path.join(d, name); os.makedirs(q, exist_ok=True)
        json.dump(dmap, open(os.path.join(q, "decisions.json"), "w"))
        if rule is not None:
            json.dump(dict(rule, inputs_from="counts.json"),
                      open(os.path.join(q, "rule.json"), "w"))
        if counts is not None:
            json.dump(counts, open(os.path.join(q, "counts.json"), "w"))
        return q

    # 18. decisions.json is read at all
    s1 = mkd("s1", {"slide_1": "revenue grew", "slide_2": "churn fell"}, None, None)
    assert decisions(s1) == {"slide_1": "revenue grew", "slide_2": "churn fell"}; ok += 1
    # 19. and is PREFERRED over the table deliverable sitting beside it
    s1b = mkd("s1b", {"x": "A"}, None, None)
    with open(os.path.join(s1b, "table.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["id", "v"]); w.writerow(["x", "IGNORED"])
    json.dump({"deliverable": "table.csv"}, open(os.path.join(s1b, "manifest.json"), "w"))
    assert decisions(s1b) == {"x": "A"}, decisions(s1b); ok += 1

    # 19b. the table is found by the manifest's name, whatever it is; a table the
    #      manifest does not name is not read, and neither is a non-table deliverable
    s1c = os.path.join(d, "s1c"); os.makedirs(s1c)
    open(os.path.join(s1c, "any_name.csv"), "w").write("id,v\nx,A\n")
    assert decisions(s1c) == {}, decisions(s1c)
    json.dump({"deliverable": "any_name.csv"}, open(os.path.join(s1c, "manifest.json"), "w"))
    assert decisions(s1c) == {"x": "A"}, decisions(s1c)
    open(os.path.join(s1c, "report.md"), "w").write("id,v\nx,B\n")
    json.dump({"deliverable": "report.md"}, open(os.path.join(s1c, "manifest.json"), "w"))
    assert decisions(s1c) == {}, decisions(s1c); ok += 1
    # 19c. a threshold rule's inputs are keyed by item id; a bare list is refused, not guessed at
    s1d = mkd("s1d", {"a": "YES"}, R30, [{"n": 50}])
    rv, why = replay(s1d); assert rv == "REPLAY_UNAVAILABLE" and "keyed by item id" in why, (rv, why); ok += 1

    # 20. a NON-TABULAR deliverable: evidence moves, no decision moves
    E = {"n": 30}
    s2 = mkd("s2", {"slide_1": "revenue grew"}, R30, E)
    s3 = mkd("s3", {"slide_1": "revenue grew"}, R30, dict(E, extra="label text"))
    r, n = compare(s2, s3)
    assert r == "NO_OUTPUT_DELTA" and "verdicts changed=0" in n, (r, n); ok += 1

    # 21. one decision reworded IS an output change
    s4 = mkd("s4", {"slide_1": "revenue fell"}, R30, E)
    r, n = compare(s2, s4); assert "outputs" in n and "verdicts changed=1" in n, (r, n); ok += 1

    # 22. ADDING an item counts as a change
    s5 = mkd("s5", {"slide_1": "revenue grew", "slide_9": "new claim"}, R30, E)
    r, n = compare(s2, s5); assert "verdicts changed=1" in n, (r, n); ok += 1
    # 23. REMOVING one counts too (a "for k in child" loop would miss this)
    r, n = compare(s5, s2); assert "verdicts changed=1" in n, (r, n); ok += 1
    # 23b. the same answer written two ways is not a change ('3.0' then 3.0)...
    n1 = mkd("n1", {"a": "3.0", "b": 5}, R30, E)
    n2 = mkd("n2", {"a": 3.0, "b": 5.0}, R30, E)
    r, n = compare(n1, n2); assert r == "NO_DELTA" and "verdicts changed=0" in n, (r, n); ok += 1
    # ...and a different number still is
    n3 = mkd("n3", {"a": 3.5, "b": 5.0}, R30, E)
    r, n = compare(n2, n3); assert "outputs" in n and "verdicts changed=1" in n, (r, n); ok += 1

    # 23c. the deliverable's bytes are REPORTED, never decide: a repaired text with
    # the same decisions and evidence reads "bytes changed=yes" and is still NO_DELTA.
    def mkdel(name, text, manifest=True):
        q = mkd(name, {"slide_1": "revenue grew"}, R30, E)
        open(os.path.join(q, "report.md"), "w").write(text)
        if manifest:
            json.dump({"deliverable": "report.md"}, open(os.path.join(q, "manifest.json"), "w"))
        return q
    t1, t2, t3 = mkdel("t1", "Revenue > 2.9"), mkdel("t2", "Revenue > 2.85"), mkdel("t3", "Revenue > 2.9")
    r, n = compare(t1, t2)
    assert r == "NO_DELTA" and "deliverable bytes changed=yes" in n, (r, n); ok += 1
    r, n = compare(t1, t3); assert "deliverable bytes changed=no" in n, (r, n); ok += 1
    r, n = compare(t1, mkdel("t4", "x", manifest=False))
    assert "deliverable bytes changed=unknown" in n, (r, n); ok += 1

    # AN EMPTY DIRECTORY NAMED evidence MUST NOT SHADOW THE REAL STORE.

    # Receipts on disk and cited must not read as untraceable because an

    # empty <run>/panel/evidence sits nearer the version dir than <run>/evidence.

    import tempfile as _tf

    _root = _tf.mkdtemp()

    _v = os.path.join(_root, "panel", "versions", "v1")

    os.makedirs(_v)

    os.makedirs(os.path.join(_root, "panel", "evidence"))      # the empty decoy

    os.makedirs(os.path.join(_root, "evidence"))                 # the real one

    open(os.path.join(_root, "evidence", "EVdeadbeef.json"), "w").write("{}")

    _got = ev_store(_v)

    assert _got == os.path.join(_root, "evidence"), (

        "ev_store picked %r; an EMPTY evidence dir shadowed the real store" % _got)

    ok += 1

    # and with no receipts anywhere, it still names a directory rather than crashing

    os.remove(os.path.join(_root, "evidence", "EVdeadbeef.json"))

    assert ev_store(_v).endswith("evidence")

    ok += 1

    # ---- program and written forms: any deliverable, not only yes/no
    global REPLAY_TIMEOUT
    REPLAY_TIMEOUT = 5
    run = tempfile.mkdtemp()
    os.makedirs(os.path.join(run, "panel", "versions"))
    open(os.path.join(run, "inp.csv"), "w").write("a,2\nb,3\n")        # a task input at the run root

    def mkv(name, dec, rule, prog=None, task_class="CHECKABLE"):
        p = os.path.join(run, "panel", "versions", name); os.makedirs(p)
        json.dump(dec, open(os.path.join(p, "decisions.json"), "w"))
        json.dump(rule, open(os.path.join(p, "rule.json"), "w"))
        if prog is not None:
            open(os.path.join(p, "make.py"), "w").write(prog)
        json.dump({"task_class": task_class}, open(os.path.join(run, "panel", "contract.json"), "w"))
        return p

    # doubles each input row: reads a ROOT file, writes decisions.json
    DOUBLE = ("import csv, json\n"
              "json.dump({k: float(v) * 2 for k, v in csv.reader(open('inp.csv'))},"
              " open('decisions.json', 'w'))\n")
    P = {"program": "make.py"}
    p1 = mkv("p1", {"a": 4, "b": 6}, P, DOUBLE)
    # 18. a program that regenerates the outputs replays OK
    rv, why = replay(p1); assert rv == "REPLAY_OK", (rv, why); ok += 1
    # 19. ...and compare() calls it CONSISTENT_ONLY, never SUBSTANTIVE: replay proves
    #     reproducibility, not truth (a hard-coded program replays too)
    p0 = mkv("p0", {"a": 1, "b": 1}, P, DOUBLE.replace("* 2", "* 0 + 1"))
    r, n = compare(p0, p1); assert r == "CONSISTENT_ONLY", (r, n); ok += 1
    # 20. outputs the program does not regenerate -> INVALID
    p2 = mkv("p2", {"a": 4, "b": 7}, P, DOUBLE)
    r, n = compare(p1, p2); assert r == "INVALID" and "differ" in n, (r, n); ok += 1
    # 21. a missing or extra item is a mismatch, not a pass
    p3 = mkv("p3", {"a": 4, "b": 6, "c": 0}, P, DOUBLE)
    rv, why = replay(p3); assert rv == "REPLAY_MISMATCH" and "extra" in why, (rv, why); ok += 1
    # 22. float tolerance: 6.0000001 matches 6, 6.01 does not
    p4 = mkv("p4", {"a": 4, "b": 6.0000001}, P, DOUBLE)
    assert replay(p4)[0] == "REPLAY_OK"; ok += 1
    p5 = mkv("p5", {"a": 4, "b": 6.01}, P, DOUBLE)
    assert replay(p5)[0] == "REPLAY_MISMATCH"; ok += 1
    # 23. a crashing program and a hanging program both fail closed
    p6 = mkv("p6", {"a": 4, "b": 6}, P, "raise SystemExit(3)\n")
    assert replay(p6)[0] == "REPLAY_MISMATCH"; ok += 1
    # ...and one that writes unreadable outputs (must not crash the gate)
    p6c = mkv("p6c", {"a": 4, "b": 6}, P, "open('decisions.json', 'w').write('{not json')\n")
    rv, why = replay(p6c); assert rv == "REPLAY_MISMATCH" and "unreadable" in why, (rv, why); ok += 1
    # ...including one that wrote the RIGHT outputs and then failed (isolates the exit check)
    p6b = mkv("p6b", {"a": 4, "b": 6}, P, DOUBLE + "raise SystemExit(1)\n")
    rv, why = replay(p6b); assert rv == "REPLAY_MISMATCH" and "exited" in why, (rv, why); ok += 1
    p7 = mkv("p7", {"a": 4, "b": 6}, P, "while True: pass\n")
    rv, why = replay(p7); assert rv == "REPLAY_MISMATCH" and "finish" in why, (rv, why); ok += 1
    # 24. the outputs are deleted from the copy: a program that only reads them back fails
    p8 = mkv("p8", {"a": 4, "b": 6}, P, "import shutil; shutil.copy('decisions.json', 'x')\n")
    assert replay(p8)[0] == "REPLAY_MISMATCH"; ok += 1
    # 24b. ...and the DELIVERABLE is deleted too, whatever it is called: the name
    #      comes from the version's manifest, not from a file name known here.
    READBACK = ("import json\n"
                "json.dump({l.split('=')[0]: float(l.split('=')[1]) for l in open('report.md').read().split()},"
                " open('decisions.json', 'w'))\n")
    p8b = mkv("p8b", {"a": 4, "b": 6}, P, READBACK)
    open(os.path.join(p8b, "report.md"), "w").write("a=4 b=6\n")
    json.dump({"deliverable": "report.md"}, open(os.path.join(p8b, "manifest.json"), "w"))
    assert replay(p8b)[0] == "REPLAY_MISMATCH", replay(p8b); ok += 1
    # 25. a version-dir file is not overwritten by a same-named root file
    p9 = mkv("p9", {"a": 20, "b": 30}, P, DOUBLE.replace("* 2", "* 1"))
    open(os.path.join(p9, "inp.csv"), "w").write("a,20\nb,30\n")
    assert replay(p9)[0] == "REPLAY_OK"; ok += 1
    # 25b. a program WITH its per-item inputs file must not be refused as "not a
    #      file" (that would rewind a valid cycle).
    #      inputs_from is allowed; an unknown key is still refused, by name.
    pc = mkv("pc", {"a": 4, "b": 6}, dict(P, inputs_from="inputs.json"), DOUBLE)
    json.dump({"a": {"n": 2}, "b": {"n": 3}}, open(os.path.join(pc, "inputs.json"), "w"))
    assert replay(pc)[0] == "REPLAY_OK", replay(pc)
    r, n = compare(p0, pc); assert r == "CONSISTENT_ONLY", (r, n)    # no receipts -> unverified
    pd = mkv("pd", {"a": 4, "b": 6}, dict(P, field="x"), DOUBLE)
    rv, why = replay(pd); assert rv == "REPLAY_UNAVAILABLE" and "field" in why, (rv, why); ok += 1
    # 26. a program path outside the version dir never runs
    for i, bad in enumerate(("/bin/echo", "../p1/make.py")):
        pb = mkv("pb%d" % i, {"a": 4, "b": 6}, {"program": bad})
        assert replay(pb)[0] == "REPLAY_UNAVAILABLE", bad
    ok += 1
    # 27. written form: JUDGE_ONLY under CRAFT when decisions moved; plateau still NO_DELTA
    W = {"kind": "written"}
    w1 = mkv("w1", {"s1": "claim A"}, W, task_class="CRAFT")
    w2 = mkv("w2", {"s1": "claim B"}, W, task_class="CRAFT")
    r, n = compare(w1, w2); assert r == "JUDGE_ONLY", (r, n); ok += 1
    w3 = mkv("w3", {"s1": "claim B"}, W, task_class="CRAFT")
    r, n = compare(w2, w3); assert r == "NO_DELTA", (r, n); ok += 1
    # 28. ...but a CHECKABLE task cannot declare itself written to dodge replay
    w4 = mkv("w4", {"s1": "claim C"}, W, task_class="CHECKABLE")
    r, n = compare(w3, w4); assert r == "UNAUDITABLE", (r, n); ok += 1
    # 29. and the written form must be exact: an extra key is not the written form
    w5 = mkv("w5", {"s1": "claim C"}, {"kind": "written", "x": 1}, task_class="CRAFT")
    assert replay(w5)[0] == "REPLAY_UNAVAILABLE"; ok += 1
    # 30. REPLAY MEMO: a pass is remembered by the exact bytes it ran on, so the gate
    #     does not re-run what the seal check just ran. Any changed byte (here a task
    #     input) runs again; a failure is never remembered.
    global REPLAY_CACHE
    REPLAY_CACHE = tempfile.mkdtemp()
    rv, why = replay(p1); assert rv == "REPLAY_OK" and "already" not in why, why
    rv, why = replay(p1); assert rv == "REPLAY_OK" and "already replayed" in why, why
    open(os.path.join(run, "inp.csv"), "w").write("a,2\nb,4\n")      # an input changed
    rv, why = replay(p1); assert rv == "REPLAY_MISMATCH", (rv, why)
    open(os.path.join(run, "inp.csv"), "w").write("a,2\nb,3\n")
    n0 = len(os.listdir(REPLAY_CACHE))
    for _ in range(2):
        assert replay(p6)[0] == "REPLAY_MISMATCH"
    assert len(os.listdir(REPLAY_CACHE)) == n0, "a failed replay was remembered"
    # ...and a linked FOLDER is part of the key: repointing it runs again
    da, db = tempfile.mkdtemp(), tempfile.mkdtemp()
    os.symlink(da, os.path.join(p1, "data"))
    assert replay(p1)[0] == "REPLAY_OK"
    assert "already" in replay(p1)[1]
    os.remove(os.path.join(p1, "data")); os.symlink(db, os.path.join(p1, "data"))
    assert "already" not in replay(p1)[1], "a repointed folder link reused the memo"
    shutil.rmtree(REPLAY_CACHE); REPLAY_CACHE = None; ok += 1
    # 31. TASK INPUTS ONLY: with the recorded list set, a file the runner or the
    #     worker writes at the run root (a growing log) is not seen and does not
    #     change the memo key; a listed FOLDER is copied; an unreadable list fails
    #     closed. A memo keyed on a growing log would never hit.
    global TASK_INPUTS
    REPLAY_CACHE = tempfile.mkdtemp()
    lst = os.path.join(REPLAY_CACHE, "..", os.path.basename(REPLAY_CACHE) + "-inputs.json")
    json.dump({"inputs": ["inp.csv", "data"]}, open(lst, "w"))
    TASK_INPUTS = lst
    os.makedirs(os.path.join(run, "data"), exist_ok=True)
    open(os.path.join(run, "data", "k.txt"), "w").write("3\n")
    FOLDER = ("import csv, json\n"
              "k = float(open('data/k.txt').read())\n"
              "json.dump({a: float(v) * k for a, v in csv.reader(open('inp.csv'))},"
              " open('decisions.json', 'w'))\n")
    pf = mkv("pf", {"a": 6, "b": 9}, P, FOLDER)
    assert replay(pf)[0] == "REPLAY_OK", replay(pf)                  # folder came along
    open(os.path.join(run, "engine.log"), "a").write("a log line\n")
    assert "already replayed" in replay(pf)[1], "a log line broke the memo"
    SPY = ("import json, os\nassert not os.path.exists('engine.log')\n" + DOUBLE)
    ps = mkv("ps", {"a": 4, "b": 6}, P, SPY)
    assert replay(ps)[0] == "REPLAY_OK", replay(ps)                  # unlisted file unseen
    open(lst, "w").write("{broken")
    assert replay(ps)[0] == "REPLAY_UNAVAILABLE"                     # fail closed
    json.dump({"inputs": ["inp.csv", "../secret"]}, open(lst, "w"))
    assert replay(ps)[0] == "REPLAY_UNAVAILABLE"                     # one bad name refuses all
    TASK_INPUTS = None; os.remove(lst)
    shutil.rmtree(REPLAY_CACHE); REPLAY_CACHE = None; ok += 1

    # 32. THE PROGRAM IS THE ONLY AUTHOR OF ITS OUTPUTS (adopt_program_outputs), for any
    #     deliverable: a table and a text report. A program may write the table while
    #     the worker hand-writes decisions.json as prose keys, and the seal is then
    #     refused. Adopting makes that disagreement impossible.
    TABLE = ("import csv\n"
             "w = csv.writer(open('table.csv', 'w', newline=''))\n"
             "w.writerow(['id', 'v'])\n"
             "[w.writerow([k, float(v) * 2]) for k, v in csv.reader(open('inp.csv'))]\n")
    t1 = mkv("t1", {"policy_note": "doubled everything", "x": 1, "y": 2}, P, TABLE)
    open(os.path.join(t1, "table.csv"), "w").write("id,v\na,999\nb,6.0\n")   # hand-edited row
    json.dump({"deliverable": "table.csv"}, open(os.path.join(t1, "manifest.json"), "w"))
    rv, why = replay(t1); assert rv == "REPLAY_MISMATCH", (rv, why)          # today's refusal
    rv, why = adopt_program_outputs(t1)
    assert rv == "ADOPTED" and "table.csv: replaced (differed)" in why \
        and "decisions.json: removed" in why, (rv, why)
    assert not os.path.exists(os.path.join(t1, "decisions.json"))
    assert decisions(t1) == {"a": "4.0", "b": "6.0"}, decisions(t1)        # the hand edit is gone
    assert replay(t1)[0] == "REPLAY_OK", replay(t1); ok += 1
    # ...a text deliverable whose program writes decisions.json too: both are taken
    REPORT = DOUBLE + "open('report.md', 'w').write('doubled\\n')\n"
    t2 = mkv("t2", {"stale": 0}, P, REPORT)
    open(os.path.join(t2, "report.md"), "w").write("hand-written\n")
    json.dump({"deliverable": "report.md"}, open(os.path.join(t2, "manifest.json"), "w"))
    rv, why = adopt_program_outputs(t2)
    assert rv == "ADOPTED" and "report.md: replaced (differed)" in why \
        and "decisions.json: replaced (differed)" in why, (rv, why)
    assert open(os.path.join(t2, "report.md")).read() == "doubled\n"
    assert decisions(t2) == {"a": 4.0, "b": 6.0}, decisions(t2)
    assert replay(t2)[0] == "REPLAY_OK"
    rv, why = adopt_program_outputs(t2)                # nothing hand-written left: said so
    assert "report.md: same bytes" in why and "decisions.json: same bytes" in why, why; ok += 1
    # ...a failing program, or one that never writes the deliverable, changes NOTHING
    t3 = mkv("t3", {"a": 4}, P, "raise SystemExit(2)\n")
    json.dump({"deliverable": "table.csv"}, open(os.path.join(t3, "manifest.json"), "w"))
    open(os.path.join(t3, "table.csv"), "w").write("keep\n")
    rv, why = adopt_program_outputs(t3); assert rv == "REPLAY_MISMATCH" and "exited" in why, (rv, why)
    assert open(os.path.join(t3, "table.csv")).read() == "keep\n"
    assert json.load(open(os.path.join(t3, "decisions.json"))) == {"a": 4}
    t4 = mkv("t4", {"a": 4}, P, DOUBLE)
    json.dump({"deliverable": "table.csv"}, open(os.path.join(t4, "manifest.json"), "w"))
    rv, why = adopt_program_outputs(t4); assert rv == "REPLAY_MISMATCH" and "did not write" in why, (rv, why)
    assert json.load(open(os.path.join(t4, "decisions.json"))) == {"a": 4}; ok += 1
    # ...and a failure DURING adoption (here: removing the stale decisions.json) puts
    #     everything back -- the deliverable too -- so a refusal changes nothing
    t6 = mkv("t6", {"stale": 1}, P, TABLE)
    open(os.path.join(t6, "table.csv"), "w").write("hand\n")
    json.dump({"deliverable": "table.csv"}, open(os.path.join(t6, "manifest.json"), "w"))
    real_remove = os.remove
    def refuse(p, *a, **k):
        if p.endswith(os.path.join("t6", "decisions.json")):
            raise PermissionError("read-only")
        return real_remove(p, *a, **k)
    os.remove = refuse
    try:
        rv, why = adopt_program_outputs(t6)
    finally:
        os.remove = real_remove
    assert rv == "REPLAY_MISMATCH" and "left as it was" in why, (rv, why)
    assert open(os.path.join(t6, "table.csv")).read() == "hand\n"
    assert json.load(open(os.path.join(t6, "decisions.json"))) == {"stale": 1}; ok += 1
    # ...and a version that declares no program (a rule, or the written form) is untouched
    t5 = mkv("t5", {"a": 1}, {"kind": "written"})
    # ...a program that needs a library replays through the RUN'S OWN env, so the
    #    sealed version stays re-runnable wherever the run dir goes. A worker that
    #    installs into /tmp leaves a version that replays only while that folder
    #    exists. Generic: the runner installs
    #    nothing and knows no library name; it only runs ./.venv/bin/python.
    import subprocess as _sp, sysconfig as _sc
    venv = os.path.join(run, RUN_ENV)
    _sp.run([sys.executable, "-m", "venv", "--without-pip", venv], check=True, capture_output=True)
    site = os.path.join(venv, "lib", "python%d.%d" % sys.version_info[:2], "site-packages")
    os.makedirs(site, exist_ok=True)
    open(os.path.join(site, "only_here.py"), "w").write("VALUE = 4\n")
    NEEDS_LIB = ("import json, only_here\n"
                 "json.dump({'a': only_here.VALUE}, open('decisions.json', 'w'))\n")
    t7 = mkv("t7", {"a": 4}, P, NEEDS_LIB)
    assert _run_python(t7) == os.path.join(venv, "bin", "python"), _run_python(t7)
    assert replay(t7)[0] == "REPLAY_OK", replay(t7)          # the run's env is used
    os.rename(venv, venv + ".gone")                          # same version, env taken away
    assert _run_python(t7) == "python3"
    rv, why = replay(t7)
    assert rv == "REPLAY_MISMATCH" and "only_here" in why, (rv, why)
    os.rename(venv + ".gone", venv)
    assert replay(t7)[0] == "REPLAY_OK"; ok += 1
    assert adopt_program_outputs(t5)[0] == "NOT_PROGRAM"
    assert json.load(open(os.path.join(t5, "decisions.json"))) == {"a": 1}; ok += 1

    shutil.rmtree(run, ignore_errors=True)

    print("selfcheck %d/%d passed" % (ok, ok))

if __name__ == "__main__":
    if "--selfcheck" in sys.argv:
        selfcheck()
    else:
        if len(sys.argv) < 3:
            sys.exit("usage: cyclecheck.py <parent_version_dir> <child_version_dir> | --selfcheck")
        v, note = compare(sys.argv[1], sys.argv[2])
        print("%s: %s" % (v, note))
        sys.exit(0 if v not in ("INVALID", "UNAUDITABLE", "CONSISTENT_ONLY",
                                "NO_OUTPUT_DELTA", "JUDGE_ONLY") else 2)
