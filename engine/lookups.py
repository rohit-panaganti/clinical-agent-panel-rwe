"""The engine's door between a checking agent and the data sources it may ask.

Why it exists. The correctness judge was allowed to look a
statement up only when the WRITER had opened a project on the data hub, because
only then did the hub record the reply. An ordinary question never opens one, so
every such run told the judge "proceed without retrieval" and a finding that
needed a source could never close. A record the judge writes itself is not a
fix: it proves the judge agrees with its own file. So the engine stands in the
path. The agent's MCP file is pointed here; this forwards the call, SAVES THE
REPLY ITSELF, and refuses calls past the run's limit BEFORE they are sent.

It names no source and no tool. Every `tools/call` counts, discovery included,
so the limit is a limit on spend whatever the catalog looks like. The login
headers are added here from the engine's environment: the agent never holds them.

A refused or failed call is answered as a tool error and the run goes on -- a
check that cannot be made is "could not check", never a halt.
"""
from __future__ import annotations

import glob
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import yaml

FORWARD = ("content-type", "accept", "mcp-session-id", "mcp-protocol-version", "last-event-id")
BACK = ("content-type", "mcp-session-id")
_VAR = re.compile(r"\$\{([^}:]+)(?::-([^}]*))?\}")


def _expand(value: str, env) -> str:
    return _VAR.sub(lambda m: env.get(m[1]) or m[2] or "", value)


def _reply_text(ctype: str, body: bytes):
    """(text of the tool's reply, is_error) from a JSON or event-stream body."""
    raw = body.decode("utf-8", "replace")
    msg = None
    if "event-stream" in (ctype or ""):
        for line in raw.splitlines():
            if line.startswith("data:"):
                try:
                    d = json.loads(line[5:])
                except ValueError:
                    continue
                if isinstance(d, dict) and ("result" in d or "error" in d):
                    msg = d
    else:
        try:
            msg = json.loads(raw)
        except ValueError:
            pass
    if not isinstance(msg, dict):
        return raw, True
    if "error" in msg:
        return json.dumps(msg["error"]), True
    res = msg.get("result")
    if not isinstance(res, dict):
        return json.dumps(res), False
    parts = [c.get("text", "") for c in res.get("content") or [] if isinstance(c, dict)]
    return ("\n".join(parts) if any(parts) else json.dumps(res)), bool(res.get("isError"))


class Door:
    def __init__(self, upstreams: list, limit: int, env=None):
        env = os.environ if env is None else env
        self.limit, self.lock = int(limit), threading.Lock()
        self.up = [{"url": _expand(u["url"], env), "tools": u.get("tools"),
                    "headers": {k: _expand(v, env) for k, v in (u.get("headers") or {}).items()}}
                   for u in upstreams]
        # A header that expands to nothing is not sent. A source that declares
        # login headers and has none of them filled was given no login.
        self.configured = bool(self.up) and all(
            not u["headers"] or any(v.strip() for v in u["headers"].values()) for u in self.up)
        for u in self.up:
            u["headers"] = {k: v for k, v in u["headers"].items() if v.strip()}
        self.dir, self.records, self.port, self._srv = None, [], 0, None
        self.seen = {}      # every protocol message by method -> [count, last http status]

    # ---- lifecycle ---------------------------------------------------------
    def start(self) -> int:
        door = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                door._post(self)

            def do_GET(self):          # no server-to-client stream is offered
                self.send_response(405); self.end_headers()

            do_DELETE = do_GET

        self._srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.port = self._srv.server_address[1]
        threading.Thread(target=self._srv.serve_forever, daemon=True).start()
        return self.port

    def stop(self):
        if self._srv:
            self._srv.shutdown(); self._srv.server_close()

    def url(self, i: int) -> str:
        return "http://127.0.0.1:%d/%d" % (self.port, i)

    def begin(self, directory: str):
        """A new cycle: an empty record folder and a full allowance."""
        with self.lock:
            self.dir, self.records, self.seen = directory, [], {}

    def seal(self) -> dict:
        """Rewrite the record folder from memory, so only what passed through
        here is in it, and say what was spent."""
        with self.lock:
            if self.dir:
                os.makedirs(self.dir, exist_ok=True)
                for f in glob.glob(os.path.join(self.dir, "*")):
                    os.remove(f)
                for r in self.records:
                    self._write(r)
            by = {}
            for r in self.records:
                by[r["status"]] = by.get(r["status"], 0) + 1
            return {"limit": self.limit, "sent": sum(r["status"] in ("ok", "error", "unreachable")
                                                     for r in self.records), "by_status": by,
                    # says whether the agent's tools attached at all, lookup or no lookup
                    "protocol": {m: {"n": v[0], "http": v[1]} for m, v in sorted(self.seen.items())}}

    # ---- one request -------------------------------------------------------
    def _write(self, r):
        if self.dir:
            os.makedirs(self.dir, exist_ok=True)
            with open(os.path.join(self.dir, "L%d.json" % r["k"]), "w") as f:
                json.dump(r, f, indent=1, ensure_ascii=False)

    def _record(self, params, status, reply):
        r = {"k": len(self.records) + 1, "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
             "tool": params.get("name"), "arguments": params.get("arguments"),
             "status": status, "reply": reply}
        self.records.append(r)
        self._write(r)
        return r

    def _answer(self, h, code, body: bytes, headers=()):
        h.send_response(code)
        for k, v in headers:
            h.send_header(k, v)
        h.send_header("Content-Length", str(len(body)))
        h.end_headers()
        h.wfile.write(body)

    def _refuse(self, h, msg_id, params, status, why):
        with self.lock:
            r = self._record(params, status, why)
        body = json.dumps({"jsonrpc": "2.0", "id": msg_id, "result": {
            "isError": True, "content": [{"type": "text", "text": "%s: %s (record L%d.json)"
                                          % (status, why, r["k"])}]}}).encode()
        self._answer(h, 200, body, [("Content-Type", "application/json")])

    def _post(self, h):
        body = h.rfile.read(int(h.headers.get("Content-Length") or 0))
        try:
            up = self.up[int(h.path.strip("/").split("/")[0])]
            msg = json.loads(body or b"null")
        except (ValueError, IndexError):
            return self._answer(h, 400, b"bad request")
        if not isinstance(msg, dict):       # a batch would slip past the count
            return self._answer(h, 400, b"one message per request")
        call = msg.get("method") == "tools/call"
        params = msg.get("params") if isinstance(msg.get("params"), dict) else {}
        if call:
            # A source that declares which of its tools the agent may use is held
            # to it here: the agent's own client only hides the rest, and the
            # door holds the login.
            if up["tools"] is not None and params.get("name") not in up["tools"]:
                return self._refuse(h, msg.get("id"), params, "not_offered",
                                    "this tool is not offered to this agent")
            if not self.configured:
                return self._refuse(h, msg.get("id"), params, "not_configured",
                                    "no login for the data sources was given to this run")
            with self.lock:
                spent = sum(r["status"] != "budget_exhausted" for r in self.records)
            if spent >= self.limit:
                return self._refuse(h, msg.get("id"), params, "budget_exhausted",
                                    "this cycle's %d lookups are used" % self.limit)
        hdrs = {k: v for k, v in h.headers.items() if k.lower() in FORWARD}
        hdrs.update(up["headers"])
        try:
            with urllib.request.urlopen(urllib.request.Request(
                    up["url"], data=body, headers=hdrs, method="POST"), timeout=300) as resp:
                code, data, rh = resp.status, resp.read(), resp.headers
        except urllib.error.HTTPError as exc:
            code, data, rh = exc.code, exc.read(), exc.headers
        except OSError as exc:
            if call:
                return self._refuse(h, msg.get("id"), params, "unreachable", type(exc).__name__)
            return self._answer(h, 502, b"upstream unreachable")
        with self.lock:
            m = str(msg.get("method"))
            self.seen[m] = [self.seen.get(m, [0])[0] + 1, code]
        if call:
            text, err = _reply_text(rh.get("Content-Type", ""), data)
            with self.lock:
                self._record(params, "error" if err or code >= 400 else "ok", text)
        self._answer(h, code, data, [(k, rh[k]) for k in rh if k.lower() in BACK])


def attach(agent_dir: str, side: str, limit: int, env=None) -> Door:
    """Point every HTTP data source of `agent_dir` at a new Door and start it.

    The real addresses are kept in <side>/lookups.json the first time, so a
    restarted run (new port, same bundle copy) is pointed again, not at itself.
    """
    keep = os.path.join(side, "lookups.json")
    files = sorted(glob.glob(os.path.join(agent_dir, "tools", "mcp", "*.yaml")))
    if os.path.exists(keep):
        ups = json.load(open(keep))
    else:
        ups = {}
        for f in files:
            d = yaml.safe_load(open(f)) or {}
            if d.get("transport") in ("http", "streamable-http") and d.get("url"):
                ups[os.path.basename(f)] = {"url": d["url"], "headers": d.get("headers") or {},
                                            "tools": d.get("tools")}
        with open(keep, "w") as out:
            json.dump(ups, out, indent=1)
    names = sorted(ups)
    door = Door([ups[n] for n in names], limit, env)
    door.start()
    for i, n in enumerate(names):
        f = os.path.join(agent_dir, "tools", "mcp", n)
        d = yaml.safe_load(open(f)) or {}
        d["url"] = door.url(i)
        d.pop("headers", None)          # the door holds the login, not the agent
        with open(f, "w") as out:
            yaml.safe_dump(d, out, sort_keys=False)
    return door


def _norm(s) -> str:
    return " ".join(str(s).split())


def check_quotes(judge_file: str, directory: str) -> int:
    """Mark each finding that cites a lookup: does its quote sit in that reply?

    Sets `lookup_resolves` on findings whose source is `lookup/<file>`; returns
    how many do not resolve. A quote from a refused or failed call never does.
    """
    try:
        d = json.load(open(judge_file))
    except (OSError, ValueError):
        return 0
    bad = 0
    for f in d.get("findings") or [] if isinstance(d, dict) else []:
        if not (isinstance(f, dict) and str(f.get("source", "")).startswith("lookup/")):
            continue
        try:
            r = json.load(open(os.path.join(directory, os.path.basename(f["source"]))))
            ok = r.get("status") == "ok" and bool(_norm(f.get("quote"))) \
                and _norm(f.get("quote")) in _norm(r.get("reply"))
        except (OSError, ValueError):
            ok = False
        f["lookup_resolves"] = ok
        bad += not ok
    json.dump(d, open(judge_file, "w"), indent=1)
    return bad


def selfcheck() -> int:
    import tempfile
    seen = []

    class Hub(BaseHTTPRequestHandler):          # a stand-in data hub
        def log_message(self, *a):
            pass

        def do_POST(self):
            m = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append((self.headers.get("Authorization"), m.get("method")))
            if self.headers.get("Authorization") != "Bearer good":
                self.send_response(401); self.end_headers(); return
            out = {"jsonrpc": "2.0", "id": m.get("id"),
                   "result": {"content": [{"type": "text", "text": "the sky  is blue"}]}}
            b = ("event: message\ndata: %s\n\n" % json.dumps(out)).encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers(); self.wfile.write(b)

    hub = ThreadingHTTPServer(("127.0.0.1", 0), Hub)
    threading.Thread(target=hub.serve_forever, daemon=True).start()
    hub_url = "http://127.0.0.1:%d/mcp" % hub.server_address[1]

    def ask(door, method="tools/call", payload=None):
        body = json.dumps(payload if payload is not None else {
            "jsonrpc": "2.0", "id": 1, "method": method,
            "params": {"name": "t", "arguments": {"q": 1}}}).encode()
        try:
            with urllib.request.urlopen(urllib.request.Request(
                    door.url(0), data=body, headers={"Content-Type": "application/json"})) as r:
                return r.status, r.read().decode()
        except urllib.error.HTTPError as e:
            return e.code, e.read().decode()

    ok = 0
    with tempfile.TemporaryDirectory() as t:     # a source that declares its tools is held to them
        os.makedirs(t + "/agent/tools/mcp"); os.makedirs(t + "/side")
        yaml.safe_dump({"name": "hub", "transport": "http", "url": hub_url, "tools": ["t"],
                        "headers": {"Authorization": "${LOGIN}"}}, open(t + "/agent/tools/mcp/hub.yaml", "w"))
        door = attach(t + "/agent", t + "/side", 5, env={"LOGIN": "Bearer good"})
        assert yaml.safe_load(open(t + "/agent/tools/mcp/hub.yaml"))["tools"] == ["t"]   # the agent's client still hides the rest
        door.begin(t + "/run/lookups/v1")
        before = len(seen)
        c, b = ask(door); assert c == 200 and "sky" in b, (c, b)
        c, b = ask(door, payload={"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                                  "params": {"name": "other", "arguments": {}}})
        assert "not offered" in b and len(seen) == before + 1, (b, seen)                 # refused, and never sent
        door.seal(); door.stop(); ok += 1
        del seen[:]
    with tempfile.TemporaryDirectory() as t:
        agent, side, rec = t + "/agent", t + "/side", t + "/run/lookups/v1"
        os.makedirs(agent + "/tools/mcp"); os.makedirs(side)
        yaml.safe_dump({"name": "hub", "transport": "http", "url": hub_url,
                        "headers": {"Authorization": "${LOGIN}"}},
                       open(agent + "/tools/mcp/hub.yaml", "w"))
        door = attach(agent, side, 2, env={"LOGIN": "Bearer good"})
        y = yaml.safe_load(open(agent + "/tools/mcp/hub.yaml"))
        assert y["url"] == door.url(0) and "headers" not in y, y; ok += 1   # agent holds no login
        door.begin(rec)
        assert ask(door, "tools/list")[0] == 200; ok += 1                   # discovery of the protocol is free
        c, b = ask(door); assert c == 200 and "sky" in b, (c, b); ok += 1
        ask(door)
        c, b = ask(door); assert "budget_exhausted" in b, b; ok += 1        # third call refused...
        assert [m for _, m in seen].count("tools/call") == 2, seen; ok += 1  # ...and never sent
        assert seen[-1][0] == "Bearer good"; ok += 1                        # the door added the login
        assert ask(door, payload=[{"method": "tools/call"}])[0] == 400; ok += 1   # no batch bypass
        open(rec + "/L9.json", "w").write('{"status": "ok", "reply": "forged"}')
        open(rec + "/L1.json", "w").write('{"status": "ok", "reply": "forged"}')
        s = door.seal()
        assert s["sent"] == 2 and s["by_status"] == {"ok": 2, "budget_exhausted": 1}, s; ok += 1
        assert s["protocol"] == {"tools/call": {"n": 2, "http": 200}, "tools/list": {"n": 1, "http": 200}}, s; ok += 1
        assert sorted(os.listdir(rec)) == ["L1.json", "L2.json", "L3.json"]; ok += 1   # forged file gone
        assert json.load(open(rec + "/L1.json"))["reply"] == "the sky  is blue"; ok += 1  # edit undone
        jf = t + "/j.json"
        json.dump({"findings": [{"source": "lookup/L1.json", "quote": "the sky is blue"},
                                {"source": "lookup/L1.json", "quote": "the sky is green"},
                                {"source": "lookup/L3.json", "quote": "lookups are used"},
                                {"source": "artifact", "quote": "x"}]}, open(jf, "w"))
        assert check_quotes(jf, rec) == 2; ok += 1
        fs = json.load(open(jf))["findings"]
        assert [f.get("lookup_resolves") for f in fs] == [True, False, False, None], fs; ok += 1
        door.begin(t + "/run/lookups/v2")                                   # a new cycle: full allowance
        assert "sky" in ask(door)[1]; ok += 1
        door.stop()
        # restart: the kept address is used, not the door's own old one
        door2 = attach(agent, side, 2, env={})
        assert door2.up[0]["url"] == hub_url and not door2.configured; ok += 1
        door2.begin(t + "/run/lookups/v3")
        n = len(seen)
        assert "not_configured" in ask(door2)[1] and len(seen) == n; ok += 1   # no login: nothing sent
        door2.stop()
        half = Door([{"url": hub_url, "headers": {"Authorization": "${LOGIN}", "X-Other": "${NONE}"}}],
                    2, env={"LOGIN": "Bearer good"})
        assert half.configured and half.up[0]["headers"] == {"Authorization": "Bearer good"}; ok += 1
        dead = Door([{"url": "http://127.0.0.1:1/mcp", "headers": {}}], 2, env={}); dead.start()
        dead.begin(t + "/run/lookups/v4")
        c, b = ask(dead); assert c == 200 and "unreachable" in b, (c, b); ok += 1   # degrade, not crash
        dead.stop()
    hub.shutdown()
    print("lookups selfcheck: %d/19 OK" % ok)
    return 0 if ok == 18 else 1


if __name__ == "__main__":
    raise SystemExit(selfcheck())
