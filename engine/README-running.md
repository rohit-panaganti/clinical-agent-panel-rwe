# Running the engine

## Environment

`graph.py` needs `langgraph`; `meter.py` needs `zstandard`; `executor_profile.py` and `lookups.py` need `PyYAML`. From the repository root:

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r engine/requirements.txt PyYAML
```

`dispatch.py`, `validate.py` and `cyclecheck.py` import nothing outside the standard library, which is deliberate: they are the parts that decide whether a cycle counts.

## Tests

No test makes a model call; stand-in agents take the place of the real ones.

```sh
python engine/cyclecheck.py --selfcheck
python engine/dispatch.py
python engine/observe.py
python engine/validate.py
python engine/test_graph.py
python engine/meter.py
python engine/lookups.py
python engine/executor_profile.py selfcheck
python engine/box.py
```

`validate.py` and `test_graph.py` need the gate program. They look for `$CYCLECHECK_PY`, then `engine/cyclecheck.py`. `test_graph.py` fails loudly if it finds none: without the gate every cycle after the first is UNAUDITABLE and the tests would fail for a reason that has nothing to do with the engine. `validate.py` prints which cases it skipped.

Some sandbox checks in `box.py` depend on the machine; read the output for skipped or failed checks.

## A run with real agents

You need the Omnigent agent runtime (`omnigent` on the `PATH`, or `OMNIGENT_BIN` set to it) and your own model access configured in it.

1. Make a run folder. Put the task in it as `task.md`, with the task's input files beside it.
2. Copy `engine/cyclecheck.py` into the run folder. The engine records the gate's hash before any agent runs and refuses a gate that appears or changes later.
3. Start the run from the repository root:

```sh
python engine/graph.py --run <run folder> --bundle . --max-cycles 3
```

Options:

| option | meaning |
|---|---|
| `--max-cycles N` | at most N judged cycles (default 3) |
| `--max-minutes M` | a time limit for the whole run |
| `--no-closing` | no closing turn after the last cycle |
| `--executor <file.json>` | an executor profile: which model and harness every role runs on. `python engine/executor_profile.py schema` prints the schema. Without it the bundle runs as written in the role files |
| `--server <url>` | the agent runtime's server, when it is not the default |

What a run leaves:

- `<run folder>/panel/versions/v<N>/`: each sealed version (deliverable, `manifest.json`, `decisions.json`, `rule.json`, notes).
- `<run folder>/panel/`: the judges' findings, the assessor's union, the gate and resolver records, per cycle.
- `<run folder>/selection.json` and the delivered file: which version was delivered and why.
- `<run folder>.observe/`: the goal anchor, the blind-check records, the session list and the gate seal, kept beside the run where the agents do not work.
- `<run folder>/engine.log`: what the engine did, step by step.

The engine creates an empty Python environment at `<run folder>/.venv` and installs nothing into it. A worker program that needs a library gets it there, and the engine and the gate re-run the program through that same environment.

The look-up tools of the worker and of the correctness judge are declared in `tools/mcp/panel.yaml` and `agents/assessor/agents/judge_correctness/tools/mcp/panel.yaml`. The address there is a placeholder. Point it at your own data server and export `PANEL_AUTHORIZATION` and `PANEL_SESSION`, or leave them unset for a task that needs no look-up.
