#!/usr/bin/env python3
"""Run one Omnigent agent and wait. The ONLY place this engine calls a model.

The graph decides WHO runs and WHEN; this decides nothing. It starts an agent
(or resumes one), returns what it said and which session it said it in, and
raises on anything it cannot tell apart from success.

Retry policy, deliberately absent from this file: transport, provider and
harness failures are Omnigent's to retry inside one invocation. This layer
retries nothing. Two layers retrying the same provider failure is how one
apparent node silently consumes several agent turns and the cost model stops
being true.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import signal
import subprocess
import time

# Chrome omnigent prints around the reply. Matched as WHOLE LINES only, so a
# reply that happens to contain "omnigent:" is not eaten.
_CHROME = re.compile(r"^(omnigent: .*|Omnigent session: \S+)$")
# The negative lookahead matters: `{32}` alone matches the first 32 characters
# of a LONGER hex run, so a malformed id would be silently truncated into one
# that looks valid, and we would resume a session that is not the one we meant.
# Refusing to recognise it is right -- an id we did not receive is one we must
# never invent.
_SESSION_URL = re.compile(r"Omnigent session: \S+/c/([0-9a-f]{32})(?![0-9a-f])")

DEFAULT_TIMEOUT = 3600.0

# Omnigent's claude-sdk harness defers EVERY tool behind ToolSearch, and its
# file tools carry Omnigent names, not Claude Code's. No prompt said so, so each
# agent had to discover them: a judge that calls `Read` and `Bash` is told
# they do not exist, may never search for these, writes no file and the
# run halts. Said once here, every agent hears it, whatever its role or task.
TOOLS_LINE = ("Your file and shell tools are deferred: before your first file read, "
              "write or shell command, call ToolSearch with the query "
              "\"select:mcp__omnigent__sys_os_read,mcp__omnigent__sys_os_write,"
              "mcp__omnigent__sys_os_shell\". Tools named Read, Write or Bash do "
              "not exist here.\n\n")
# The tool note each harness needs, keyed by harness. A harness not listed here
# has no known note, so a run on it must bring its own (a profile's tools_note)
# or is refused: guessing tool names is how a judge halts a run.
# codex-native runs that harness's own file and shell tools, which need no telling.
# "codex" is the Codex harness behind a gateway provider (config/executors/*.json): the
# profile's own note for it (the same words), so a bundle may name the harness.
TOOLS_NOTES = {"claude-sdk": TOOLS_LINE, "codex-native": "",
               "codex": "You have your own file and shell tools. Use them directly, and work in the current folder.\n\n"}
# Set once per run by graph.main from the run's executor; these defaults are
# today's behaviour, so a caller that sets nothing gets exactly what it got before.
PREFACE = TOOLS_LINE
TIMEOUT = DEFAULT_TIMEOUT
# The whole run's time limit, when the run was given one (graph --max-minutes):
# the moment after which no agent may still be working. Unset: no such limit.
DEADLINE: float | None = None
# The note per agent folder, for a bundle whose roles run on different
# harnesses: each role must hear how to reach ITS tools, not the worker's.
PREFACE_BY_AGENT: dict[str, str] = {}


def preface_for(harnesses, note: str | None = None) -> str:
    """The note to put before every prompt for a run on `harnesses`.

    A profile's own `note` wins. Otherwise every harness must have a known note
    and they must agree; anything else raises ValueError (fail closed).
    """
    if note is not None:
        return note if not note or note.endswith("\n\n") else note.rstrip("\n") + "\n\n"
    notes = {TOOLS_NOTES.get(h) for h in harnesses}
    if not harnesses or None in notes or len(notes) != 1:
        raise ValueError("no known tool note for harness(es) %s; give the profile a "
                         "\"tools_note\" saying how agents reach their file and shell tools"
                         % sorted(set(map(str, harnesses))))
    return notes.pop()


def prefaces_for(harness_by_agent: dict, note: str | None = None) -> dict:
    """agent folder -> the note to put before its prompts. Fails closed.

    A profile's own `note` goes to every agent. Otherwise each agent gets the
    note its OWN harness needs, so the roles may differ; a harness with no
    known note is refused by name, exactly as preface_for refuses it.
    """
    if not harness_by_agent:
        raise ValueError("no known tool note: the bundle declares no agent; give the "
                         "profile a \"tools_note\"")
    return {os.path.realpath(a): preface_for([h], note) for a, h in harness_by_agent.items()}


def _preface(agent: str) -> str:
    """The note for this agent. A mixed bundle never falls back to a guess."""
    key = os.path.realpath(agent)
    if key in PREFACE_BY_AGENT:
        return PREFACE_BY_AGENT[key]
    if len(set(PREFACE_BY_AGENT.values())) > 1:
        raise AgentFailed("no tool note is known for %s, and this run's roles do not share "
                          "one: refusing to guess which tools it has" % agent)
    return PREFACE


# tools/mcp/panel.yaml reads these; Omnigent refuses to START an agent whose
# MCP file names an unset variable. Empty means "no PANEL login": a task that
# needs no lookup runs, and one that does finds the lookup refused and says so.
MCP_ENV = ("PANEL_AUTHORIZATION", "PANEL_SESSION")


def agent_env() -> dict:
    env = dict(os.environ)
    for k in MCP_ENV:
        env.setdefault(k, "")
    return env


def binary() -> str:
    """The omnigent executable, or a clear failure saying it is missing."""
    for cand in (os.environ.get("OMNIGENT_BIN"),
                 os.path.expanduser("~/.local/share/uv/tools/omnigent/bin/omnigent"),
                 shutil.which("omnigent")):
        if cand and os.path.exists(cand):
            return cand
    raise RuntimeError("omnigent not found; set OMNIGENT_BIN")


def split_reply(stdout: str, stderr: str = "") -> tuple[str, str | None]:
    """(reply, conversation_id). The reply is stdout; the id may be on EITHER.

    The session line goes to STDERR, by omnigent's own design -- its
    conversation_browser.announce_conversation_url prints it
    `file=sys.stderr` so it "never intermixes with a one-shot's stdout
    answer". Parsing stdout alone found no id, the engine correctly refused to
    continue without one, and a complete and valid cycle 1 was thrown away for
    it. So search both streams for the id, and keep taking the REPLY from
    stdout only -- which is the separation omnigent is maintaining.

    An empty reply comes back as "" and NEVER as a plausible-looking fragment
    of the chrome. A caller that cannot tell "no answer" from "an answer" is
    the failure this whole engine exists to avoid.
    """
    m = _SESSION_URL.search(stderr) or _SESSION_URL.search(stdout)
    cid = m.group(1) if m else None
    kept = [ln for ln in stdout.splitlines() if not _CHROME.match(ln.strip())]
    return "\n".join(kept).strip(), cid


class AgentFailed(RuntimeError):
    """The agent did not complete. Never to be read as an empty answer."""


# The run's session ledger: set once by the runner (graph.main), outside the run.
# Every session an agent answered in is appended here, a failed call included --
# it was billed too -- so the meter can price the WHOLE run, not just the judges
# (worker, assessor, judges, resolver, anchor and blind check). Unset: nothing is recorded.
LEDGER: str | None = None


def _record(agent: str, cid: str | None) -> None:
    if not (LEDGER and cid):
        return
    os.makedirs(os.path.dirname(LEDGER), exist_ok=True)
    with open(LEDGER, "a") as f:
        f.write(json.dumps({"agent": os.path.basename(agent.rstrip("/")) or agent,
                            "session": cid}) + "\n")


# Omnigent's headless CLI follows one turn for 120 s plus its own 30-minute budget
# (omnigent.chat._LOOP_TIMEOUT_S), then returns whatever text is saved so far, or
# fails -- while the agent is still working. A step cut that way (a worker still
# writing its version, an outside check) reads as a runner fault. TIMEOUT is the limit a step is meant to
# have, so the follower is told to wait that long: one limit, the engine's.
FOLLOW_UNSET = "PANEL: this omnigent has no follow budget to set"
_FOLLOW = ("import sys, omnigent.chat as c\n"
           "s = float(sys.argv.pop(1))\n"
           "if hasattr(c, '_LOOP_TIMEOUT_S'): c._LOOP_TIMEOUT_S = s\n"
           "else: print(%r, file=sys.stderr)\n"
           "sys.argv[0] = 'omnigent'\n"
           "from omnigent.cli import main\n"
           "sys.exit(main())\n" % FOLLOW_UNSET)


def _launcher(og: str, follow_s: float) -> list[str]:
    """How to start omnigent so it follows one turn for `follow_s` seconds.

    Its installed command is a small Python script; the same interpreter runs it
    with the budget set first. Anything else is started as it is.
    """
    try:
        with open(og, "rb") as f:
            first = f.readline().decode("utf-8", "replace").strip()
    except OSError:
        first = ""
    py = first[2:].strip() if first.startswith("#!") else ""
    if py and os.path.basename(py).startswith("python") and os.path.exists(py):
        return [py, "-c", _FOLLOW, "%.0f" % follow_s]
    return [og]


def _call(argv, *, cwd, timeout, env) -> subprocess.CompletedProcess:
    """Run to the end, or stop the command AND everything it started.

    A time limit that kills only the command leaves what it launched running and
    writing into the run folder after the engine has moved on.
    """
    proc = subprocess.Popen(argv, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            env=env, start_new_session=True)
    try:
        out, err = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.communicate()
        raise
    return subprocess.CompletedProcess(argv, proc.returncode, out, err)


def run_agent(agent: str, prompt: str, *, cwd: str, session: str | None = None,
              server: str | None = None, timeout: float | None = None,
              log=None) -> tuple[str, str | None]:
    """Run `agent` (a bundle path) or resume `session`. Returns (reply, session).

    `session` is what gives the worker its continuity: the same conversation,
    resumed each cycle, so it remembers what it already tried. Starting a
    fresh worker can regenerate the deliverable instead of editing it in place.
    """
    og = binary()
    timeout = TIMEOUT if timeout is None else timeout
    if DEADLINE is not None:
        left = DEADLINE - time.time()
        if left <= 0:
            raise AgentFailed("%s was not started: the run's time limit is reached" % agent)
        timeout = min(timeout, left)
    prompt = _preface(agent) + prompt
    if session:
        # The agent is named on a resume too: omnigent's documented form. Without it a
        # dedicated server (--server) can only adopt a runner that is still online, and
        # the runner of a finished turn is not.
        argv = _launcher(og, timeout) + ["run", agent, "--resume", session, "--prompt", prompt]
    else:
        argv = _launcher(og, timeout) + ["run", agent, "--prompt", prompt]
    if server:
        argv += ["--server", server]

    if log:
        log("dispatch %s%s" % (agent, " (resume %s)" % session[:8] if session else ""))

    try:
        proc = _call(argv, cwd=cwd, timeout=timeout, env=agent_env())
    except subprocess.TimeoutExpired:
        raise AgentFailed("%s produced nothing for %.0fs" % (agent, timeout))

    stdout = (proc.stdout or b"").decode("utf-8", "replace")
    stderr = (proc.stderr or b"").decode("utf-8", "replace")
    if FOLLOW_UNSET in stderr and log:
        log("%s: a step longer than 32 minutes will be cut short" % FOLLOW_UNSET)
    if proc.returncode != 0:
        _record(agent, split_reply(stdout, stderr)[1] or session)
        raise AgentFailed("%s exited %s: %s"
                          % (agent, proc.returncode, (stderr or stdout).strip()[-600:]))

    reply, cid = split_reply(stdout, stderr)
    _record(agent, cid or session)
    # A session id we did not receive must never be invented: without it the
    # next cycle would silently start a FRESH worker, which is exactly the
    # continuity failure, and it would look like a normal run.
    if session and cid and cid != session:
        raise AgentFailed("%s resumed %s but answered in %s" % (agent, session[:8], cid[:8]))
    return reply, (cid or session)


def selfcheck() -> int:
    ok = 0
    # 1. chrome is stripped, the id is found
    s = ("omnigent: Connecting to the server…\n"
         "Omnigent session: http://127.0.0.1:6799/c/" + "a" * 32 + "\n"
         "the real reply\n")
    r, cid = split_reply(s)
    assert r == "the real reply", r
    assert cid == "a" * 32, cid
    ok += 1
    # 2. a reply MENTIONING omnigent is not eaten -- whole lines only
    r, _ = split_reply("Omnigent session: x/c/" + "b" * 32 + "\nI ran omnigent: it worked\n")
    assert r == "I ran omnigent: it worked", r
    ok += 1
    # 3. no reply is "", never a shred of chrome
    r, cid = split_reply("omnigent: Launching your agent…\n"
                         "Omnigent session: x/c/" + "c" * 32 + "\n")
    assert r == "", repr(r)
    assert cid == "c" * 32
    ok += 1
    # 4. no session line at all -> None, not a guess
    r, cid = split_reply("just output\n")
    assert cid is None and r == "just output", (r, cid)
    ok += 1
    # 5. a 31- or 33-char id is not an id
    for n in (31, 33):
        _, cid = split_reply("Omnigent session: x/c/" + "d" * n + "\n")
        assert cid is None, (n, cid)
    ok += 1
    # 6. THE REAL SHAPE, which cost a complete cycle: omnigent announces the
    #    session on STDERR on purpose, so a parser reading only stdout finds no
    #    id, and an engine that (correctly) refuses to run on without one
    #    throws the finished work away.
    r, cid = split_reply("the real reply\n",
                         "omnigent: Launching your agent…\n"
                         "Omnigent session: http://127.0.0.1:6767/c/" + "e" * 32 + "\n")
    assert cid == "e" * 32, cid
    assert r == "the real reply", r
    ok += 1
    # 7. the reply still comes from STDOUT only -- stderr chatter is not an answer
    r, _ = split_reply("", "Omnigent session: x/c/" + "f" * 32 + "\nsome warning\n")
    assert r == "", repr(r)
    ok += 1
    # 8. every agent is told its tool names, whatever it was asked
    seen = {}
    global _call
    real = _call
    _call = lambda argv, **kw: (seen.update(argv=argv, env=kw.get("env")),
                                subprocess.CompletedProcess(argv, 0, b"hi", b""))[1]
    try:
        run_agent("/x", "do the task", cwd=".")
    finally:
        _call = real
    p = seen["argv"][seen["argv"].index("--prompt") + 1]
    assert p.startswith(TOOLS_LINE) and p.endswith("do the task"), p
    ok += 1
    # 9. the MCP login variables always exist for the agent, so a bundle that
    #    declares the PANEL server still starts with no login set
    assert all(k in seen["env"] for k in MCP_ENV), sorted(seen["env"])
    ok += 1
    # 10. THE LEDGER: every session an agent answered in is recorded for the
    #     meter -- a failed call too, because it was billed. A fake omnigent
    #     prints its session on stderr and exits 0, then 1.
    import tempfile
    global LEDGER
    tmp = tempfile.mkdtemp()
    LEDGER = os.path.join(tmp, "side", "sessions.jsonl")
    fake = os.path.join(tmp, "og")
    for code, sid in ((0, "1" * 32), (1, "2" * 32)):
        open(fake, "w").write("#!/bin/sh\necho 'Omnigent session: x/c/%s' >&2\necho hi\n"
                              "exit %d\n" % (sid, code))
        os.chmod(fake, 0o755)
        old = os.environ.get("OMNIGENT_BIN")
        os.environ["OMNIGENT_BIN"] = fake
        try:
            run_agent("/b/agents/assessor", "p", cwd=tmp)
        except AgentFailed:
            pass
        finally:
            if old is None:
                os.environ.pop("OMNIGENT_BIN")
            else:
                os.environ["OMNIGENT_BIN"] = old
    got = [json.loads(l) for l in open(LEDGER)]
    assert got == [{"agent": "assessor", "session": "1" * 32},
                   {"agent": "assessor", "session": "2" * 32}], got
    LEDGER = None
    # 11. a resume names the agent as well as the session (see run_agent)
    args = os.path.join(tmp, "args")
    open(fake, "w").write("#!/bin/sh\nprintf '%%s\\n' \"$@\" > %s\necho 'Omnigent session: x/c/%s' >&2\n" % (args, "3" * 32))
    old = os.environ.get("OMNIGENT_BIN")
    os.environ["OMNIGENT_BIN"] = fake
    try:
        run_agent("/b/agents/assessor", "p", cwd=tmp, session="3" * 32, server="http://s")
    finally:
        os.environ.pop("OMNIGENT_BIN") if old is None else os.environ.__setitem__("OMNIGENT_BIN", old)
    sent = open(args).read().split("\n")
    assert sent[:4] == ["run", "/b/agents/assessor", "--resume", "3" * 32] and sent[-3:-1] == ["--server", "http://s"], sent
    ok += 1
    shutil.rmtree(tmp)
    ok += 1
    # 11. THE RUN'S NOTE AND TIME LIMIT: claude-sdk keeps today's note; a run's
    #     own note and timeout reach the call; an unknown harness is refused.
    global PREFACE, TIMEOUT
    assert preface_for(["claude-sdk"]) == TOOLS_LINE
    assert preface_for(["openai-agents"], "Use sys_os_read.") == "Use sys_os_read.\n\n"
    assert preface_for(["x"], "") == ""
    for hs in (["openai-agents"], [], ["claude-sdk", "pi"]):
        try:
            preface_for(hs); raise AssertionError("no note accepted for %s" % hs)
        except ValueError as exc:
            assert "tools_note" in str(exc), exc
    seen.clear()
    _call = lambda argv, **kw: (seen.update(argv=argv, timeout=kw.get("timeout")),
                                subprocess.CompletedProcess(argv, 0, b"hi", b""))[1]
    PREFACE, TIMEOUT = "NOTE\n\n", 12.0
    try:
        run_agent("/x", "task", cwd=".")
        assert seen["argv"][seen["argv"].index("--prompt") + 1] == "NOTE\n\ntask", seen
        assert seen["timeout"] == 12.0, seen
        run_agent("/x", "task", cwd=".", timeout=5)
        assert seen["timeout"] == 5, seen
        # 12. ROLES ON DIFFERENT HARNESSES each hear their own note (a
        #     worker with reviewers on another harness must not be refused outright
        #     because one note is sent to everyone). An unknown harness is still
        #     refused by name, and a mixed run never guesses for an unlisted agent.
        by = prefaces_for({"/w": "claude-sdk", "/w/agents/judge": "codex-native"})
        assert by == {os.path.realpath("/w"): TOOLS_LINE, os.path.realpath("/w/agents/judge"): ""}, by
        assert prefaces_for({"/w": "x", "/j": "y"}, "N") == {os.path.realpath("/w"): "N\n\n",
                                                             os.path.realpath("/j"): "N\n\n"}
        for bad in ({"/w": "claude-sdk", "/j": "openai-agents"}, {}):
            try:
                prefaces_for(bad); raise AssertionError("accepted %s" % bad)
            except ValueError as exc:
                assert "tools_note" in str(exc), exc
        PREFACE_BY_AGENT.update(by)
        run_agent("/w/agents/judge", "task", cwd=".")
        assert seen["argv"][seen["argv"].index("--prompt") + 1] == "task", seen
        run_agent("/w", "task", cwd=".", session="s" * 32)          # a resumed worker: still its own note
        assert seen["argv"][seen["argv"].index("--prompt") + 1] == TOOLS_LINE + "task", seen
        try:
            run_agent("/elsewhere", "task", cwd="."); raise AssertionError("guessed a note")
        except AgentFailed as exc:
            assert "refusing to guess" in str(exc), exc
        PREFACE_BY_AGENT.clear()
        run_agent("/elsewhere", "task", cwd=".")                    # one harness: today's behaviour
        assert seen["argv"][seen["argv"].index("--prompt") + 1] == "NOTE\n\ntask", seen
    finally:
        _call, PREFACE, TIMEOUT = real, TOOLS_LINE, DEFAULT_TIMEOUT
        PREFACE_BY_AGENT.clear()
    ok += 1
    # 13. THE TIME LIMIT STOPS EVERYTHING THE STEP STARTED, not only the command:
    #     a fake omnigent starts a helper and waits on it; after the limit the
    #     helper must be gone too, and at once -- stopping only the command waits
    #     on the helper's open output for as long as the helper lives.
    tmp = tempfile.mkdtemp()
    fake, pidf = os.path.join(tmp, "og"), os.path.join(tmp, "pid")
    open(fake, "w").write("#!/bin/sh\nsleep 60 &\necho $! > %s\nwait\n" % pidf)
    os.chmod(fake, 0o755)
    old = os.environ.get("OMNIGENT_BIN")
    os.environ["OMNIGENT_BIN"] = fake
    t0 = time.time()
    try:
        run_agent("/x", "p", cwd=tmp, timeout=1.5)
        raise AssertionError("a stuck step was not stopped")
    except AgentFailed as exc:
        assert "produced nothing" in str(exc), exc
    finally:
        os.environ.pop("OMNIGENT_BIN") if old is None else os.environ.__setitem__("OMNIGENT_BIN", old)
    assert time.time() - t0 < 20, "the time limit returned %.0fs late" % (time.time() - t0)
    helper = int(open(pidf).read())
    for _ in range(40):                                  # the kill is asynchronous
        try:
            os.kill(helper, 0); time.sleep(0.05)
        except ProcessLookupError:
            break
    else:
        os.kill(helper, signal.SIGKILL)
        raise AssertionError("the step's helper process outlived the time limit")
    ok += 1
    # 14. THE FOLLOW BUDGET: omnigent's own command (a Python script) is started
    #     with the step's limit as its budget; anything else is started as it is.
    import sys
    script = os.path.join(tmp, "ogpy")
    open(script, "w").write("#!%s\nprint('x')\n" % sys.executable)
    assert _launcher(script, 77) == [sys.executable, "-c", _FOLLOW, "77"], _launcher(script, 77)
    assert _launcher(fake, 77) == [fake] and _launcher(os.path.join(tmp, "none"), 77)[0].endswith("none")
    compile(_FOLLOW, "follow", "exec")
    seen.clear()
    _call = lambda argv, **kw: (seen.update(argv=argv),
                                subprocess.CompletedProcess(argv, 0, b"hi", b""))[1]
    os.environ["OMNIGENT_BIN"] = script
    try:
        run_agent("/x", "p", cwd=tmp, timeout=33)
    finally:
        _call = real
        os.environ.pop("OMNIGENT_BIN") if old is None else os.environ.__setitem__("OMNIGENT_BIN", old)
    assert seen["argv"][:5] == [sys.executable, "-c", _FOLLOW, "33", "run"], seen["argv"][:5]
    ok += 1
    # 15. THE RUN'S TIME LIMIT bounds every call: a step gets what is left of it,
    #     never more, and once it is reached no agent is started at all.
    global DEADLINE
    seen.clear()
    _call = lambda argv, **kw: (seen.update(timeout=kw.get("timeout")),
                                subprocess.CompletedProcess(argv, 0, b"hi", b""))[1]
    try:
        DEADLINE = time.time() + 40
        run_agent("/x", "p", cwd=tmp, timeout=500)
        assert 30 < seen["timeout"] <= 40, seen
        run_agent("/x", "p", cwd=tmp, timeout=5)
        assert seen["timeout"] == 5, seen
        DEADLINE = time.time() - 1
        seen.clear()
        try:
            run_agent("/x", "p", cwd=tmp); raise AssertionError("an agent started after the limit")
        except AgentFailed as exc:
            assert "time limit is reached" in str(exc) and not seen, (exc, seen)
    finally:
        _call, DEADLINE = real, None
    shutil.rmtree(tmp)
    ok += 1
    print("dispatch selfcheck %d/15 passed" % ok)
    return 0


if __name__ == "__main__":
    raise SystemExit(selfcheck())
