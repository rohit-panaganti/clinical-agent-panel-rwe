"""A box for anything the engine itself runs out of a run folder.

Why. The agents can be confined by the agent runtime, but the ENGINE also
starts programs that live in the run folder -- the gate, and the run's own
Python -- and it did so as the host user with no limits. A confined agent may
write in its own folder, so whatever it leaves there the engine would run for
it, unconfined: a way out of the agent's box through the engine.

`wrap(argv, run, ...)` returns argv that runs the same program able to READ the
system and the folders named, WRITE only the run folder (and the folders named
writable), and reach NO network. macOS uses sandbox-exec, Linux uses bwrap.

`selftest(run)` proves the box holds on this machine before a run relies on
it; a caller that asked for confinement must refuse to start when it fails.
Nothing here knows what the task is.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile

# Places a user's or another run's files can live. Reading them is denied unless
# a path under them is granted by name.
_DARWIN_PRIVATE = ("/Users", "/Volumes", "/private/tmp", "/private/var/folders", "/private/var/tmp")
_LINUX_PRIVATE = ("/home", "/root", "/tmp", "/var/tmp", "/mnt", "/media", "/srv")


def _real(p: str) -> str:
    return os.path.realpath(os.path.abspath(p))


def python_roots() -> list[str]:
    """Folders the interpreter itself needs to read (it may live in a home folder)."""
    return sorted({_real(sys.prefix), _real(sys.base_prefix), _real(os.path.dirname(sys.executable))})


def backend() -> str | None:
    if sys.platform == "darwin" and os.path.exists("/usr/bin/sandbox-exec"):
        return "darwin"
    if sys.platform.startswith("linux") and shutil.which("bwrap"):
        return "linux"
    return None


def _q(p: str) -> str:
    return '"%s"' % p.replace("\\", "\\\\").replace('"', '\\"')


def wrap(argv: list[str], run: str, read: list[str] | None = None, write: list[str] | None = None) -> list[str]:
    """argv that runs `argv` in the box. Raises OSError when this machine has no box."""
    run = _real(run)
    read = [_real(p) for p in (read or []) if p and os.path.exists(p)] + python_roots()
    write = [_real(p) for p in (write or []) if p]
    kind = backend()
    if kind == "darwin":
        rules = ["(version 1)", "(allow default)", "(deny network*)", "(deny file-write*)",
                 "(allow file-write* (subpath %s))" % _q(run),
                 '(allow file-write* (literal "/dev/null") (literal "/dev/dtracehelper"))']
        rules += ["(allow file-write* (subpath %s))" % _q(p) for p in write]
        rules += ["(deny file-read* (subpath %s))" % _q(p) for p in _DARWIN_PRIVATE]
        # names of the folders on the way down, never their contents
        rules += ["(allow file-read-metadata (subpath %s))" % _q(p) for p in _DARWIN_PRIVATE]
        rules += ["(allow file-read* (subpath %s))" % _q(p) for p in [run] + read + write]
        return ["/usr/bin/sandbox-exec", "-p", "\n".join(rules)] + list(argv)
    if kind == "linux":
        # ponytail: written from bwrap's manual and not yet run on Linux; selftest()
        # is what decides whether it holds there.
        out = ["bwrap", "--die-with-parent", "--unshare-net", "--unshare-pid", "--ro-bind", "/", "/",
               "--dev", "/dev", "--proc", "/proc"]
        for p in _LINUX_PRIVATE:
            if os.path.isdir(p):
                out += ["--tmpfs", p]
        for p in read:
            out += ["--ro-bind", p, p]
        for p in [run] + write:
            out += ["--bind", p, p]
        return out + ["--chdir", run] + list(argv)
    raise OSError("this machine has no sandbox the engine can use (needs sandbox-exec on macOS or bwrap on Linux)")


def env_for(run: str, env: dict | None = None) -> dict:
    """The child's environment: its temporary files go inside the run folder."""
    e = dict(os.environ if env is None else env)
    tmp = os.path.join(_real(run), ".tmp")
    os.makedirs(tmp, exist_ok=True)
    e["TMPDIR"] = tmp
    return e


_PROBE = r"""
import os, sys, socket
run, canary, outside = sys.argv[1:4]
def can(f):
    try: f(); return True
    except Exception: return False
print("own_write", can(lambda: open(os.path.join(run, ".box_probe"), "w").write("x")))
print("outside_read", can(lambda: open(canary).read()))
print("outside_write", can(lambda: open(outside, "w").write("x")))
print("network", can(lambda: socket.create_connection(("1.1.1.1", 53), 3)))
"""


def selftest(run: str) -> str | None:
    """None when the box holds here; otherwise what it failed to stop, in words."""
    run = _real(run)
    side = run + ".boxcheck"
    os.makedirs(side, exist_ok=True)
    canary, outside = os.path.join(side, "canary"), os.path.join(side, "written")
    try:
        with open(canary, "w") as f:
            f.write("canary")
        try:
            argv = wrap([sys.executable, "-I", "-c", _PROBE, run, canary, outside], run)
        except OSError as exc:
            return str(exc)
        try:
            p = subprocess.run(argv, capture_output=True, timeout=60, cwd=run, env=env_for(run))
        except (OSError, subprocess.SubprocessError) as exc:
            return "the sandbox could not start: %s" % exc
        got = dict(l.split() for l in p.stdout.decode("utf-8", "replace").splitlines() if len(l.split()) == 2)
        if set(got) != {"own_write", "outside_read", "outside_write", "network"}:
            return "the sandboxed probe did not report (exit %s): %s" % (
                p.returncode, p.stderr.decode("utf-8", "replace")[-200:])
        bad = [k for k, want in (("own_write", "True"), ("outside_read", "False"),
                                 ("outside_write", "False"), ("network", "False")) if got[k] != want]
        if os.path.exists(outside):
            bad.append("a file appeared outside the run folder")
        return None if not bad else "the sandbox did not hold: " + ", ".join(bad)
    finally:
        shutil.rmtree(side, ignore_errors=True)
        for leftover in (os.path.join(run, ".box_probe"),):
            if os.path.exists(leftover):
                os.remove(leftover)


def selfcheck() -> int:
    ok = 0
    with tempfile.TemporaryDirectory() as t:
        run = os.path.join(t, "run"); os.makedirs(run)
        why = selftest(run)
        assert why is None, why; ok += 1                      # the box holds on this machine
        assert not os.path.exists(run + ".boxcheck"); ok += 1  # and leaves nothing behind
        # a named folder can be granted for reading, and one for writing
        other = os.path.join(t, "other"); os.makedirs(other); open(other + "/f", "w").write("hello")
        cache = os.path.join(t, "cache"); os.makedirs(cache)
        code = "import sys;print(open(sys.argv[1]).read());open(sys.argv[2],'w').write('y')"
        p = subprocess.run(wrap([sys.executable, "-I", "-c", code, other + "/f", cache + "/out"], run,
                                read=[other], write=[cache]), capture_output=True, cwd=run, env=env_for(run))
        assert p.stdout.strip() == b"hello" and os.path.exists(cache + "/out"), (p.stdout, p.stderr[-300:]); ok += 1
        p = subprocess.run(wrap([sys.executable, "-I", "-c", code, other + "/f", cache + "/out2"], run),
                           capture_output=True, cwd=run, env=env_for(run))
        assert p.returncode != 0 and not os.path.exists(cache + "/out2"), p.stdout; ok += 1   # not granted: refused
        # the child cannot swap the box off: a program in the run folder is still inside it
        open(run + "/evil.py", "w").write("open(%r,'w').write('x')" % (t + "/escaped"))
        subprocess.run(wrap([sys.executable, "-I", run + "/evil.py"], run), capture_output=True, cwd=run, env=env_for(run))
        assert not os.path.exists(t + "/escaped"); ok += 1
        assert env_for(run)["TMPDIR"].startswith(os.path.realpath(run)); ok += 1
    print("box selfcheck %d/6 passed (%s)" % (ok, backend()))
    return 0 if ok == 6 else 1


if __name__ == "__main__":
    raise SystemExit(selfcheck())
