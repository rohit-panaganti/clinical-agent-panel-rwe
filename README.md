# Agent panel engine (generalized)

This repository holds a generalized version of the code used for the study described in the companion manuscript. It is the full engine, with the content that belonged to particular tasks taken out. It is not the exact snapshot that produced the study's results, and running it is not a reproduction of the paper's numbers. The section "How this differs from the code used for the study" lists the differences.

## What the engine does

One worker answers a task. Three judges criticize the answer, and program code decides which version is delivered.

1. A separate agent writes success criteria (the goal anchor) from the task text alone, before the worker starts.
2. **Worker:** one agent in one resumed session builds the deliverable, and where the task allows it the program that makes it, then seals it as a version. Code records file hashes and replays the program.
3. **Judges:** three separate sessions critique the sealed version, one lens each: correctness, completeness, groundedness. They do not edit it.
4. **Assessor:** combines the findings (a union, not a vote).
5. **Gate:** `engine/cyclecheck.py` compares the new version with its parent: did any decision change, and does the declared rule or program reproduce the decisions?
6. **Blind check:** from the second cycle, an agent compares the new version with the best so far, in both orders, without being told which is newer.
7. **Resolver:** a model agent decides the next step (continue, raise the bar, rewind, stop); code checks that the decision is allowed.
8. **Delivery:** code delivers one sealed version after checking its hash. It can be the first draft.

The judges are not given the rubric, any score or the goal anchor.

## Repository layout

| Path | Contents |
|---|---|
| `config.yaml` | Worker role instructions |
| `agents/` | Assessor, the three judges, resolver |
| `observe/` | Goal-anchor writer and blind check |
| `engine/graph.py` | The cycle driver |
| `engine/validate.py` | The checks on files a cycle leaves on disk |
| `engine/cyclecheck.py` | The gate program |
| `engine/` (other files) | Agent dispatch, cost meter, sandbox, look-up door, executor profiles, history ledger, tests |
| `tools/` | Data-server declaration (the address is a placeholder) |
| `RULES.md` | Each rule, why it exists, and where it is enforced |

## How to run it

Set up Python (3.10 or later) from the repository root:

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r engine/requirements.txt PyYAML
```

Run the tests. They use stand-in agents and make no model call:

```sh
python engine/cyclecheck.py --selfcheck
python engine/dispatch.py
python engine/observe.py
python engine/validate.py
python engine/test_graph.py
```

Run a task with real agents. This needs the Omnigent agent runtime on your machine (`omnigent` on the `PATH`, or `OMNIGENT_BIN` set) and your own model access:

```sh
mkdir my_run
cp my_task.md my_run/task.md            # the task, in words; put the task's input files beside it
cp engine/cyclecheck.py my_run/         # the gate must be in the run folder before the run starts
python engine/graph.py --run my_run --bundle . --max-cycles 3
```

The delivered file and `selection.json` are written to the run folder; the versions and the records of every cycle are under `my_run/panel/`. `engine/README-running.md` has the options and the details.

## How this differs from the code used for the study

- **Names.** The internal product name was replaced by `panel` in file contents, folder names (the run-state folder is `panel/`) and environment variables (`PANEL_*`).
- **Task content removed.** Development notes, measurements and examples that named a particular task, dataset or run were removed from comments, documents and test data, or reworded in task-neutral terms. A block of worker instructions that applied to one task only is not included.
- **Gate program, two changes to code paths.** (1) When a version has no `decisions.json`, the gate reads a CSV deliverable as a table of decisions. The study's gate looked for one fixed file name; this version reads whichever file the version's own `manifest.json` names. (2) For a threshold rule, the study's gate also accepted the per-item inputs as a list of rows carrying one fixed id field; this version accepts the form the worker instructions describe, an object keyed by item id, and refuses a list.
- **Role descriptions.** One-line descriptions that referred to other software were shortened. The role instructions are otherwise the same text with the names changed.
- **Tests.** Test data use neutral names. Two gate self-check cases were added for the two changes above. The tests look for the gate beside the engine.
- **Addresses.** The data-server address is a placeholder; no server address, account or key is in this repository.
- **Documents.** `RULES.md` keeps the rules, their reasons and where each is enforced; the development measurements and the run-by-run history are not included.

## Limits for readers

- Some behaviour is an instruction to a model, not a guarantee enforced by code (see `RULES.md`).
- Running it needs your own model access; model outputs vary between runs.
- Task data are not included.
- The tests exercise the engine's mechanics with stand-in agents. They say nothing about the quality of answers with real models.
