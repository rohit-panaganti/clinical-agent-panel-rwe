# The rules, why each exists, and where it is enforced

Every rule below is in the system because something failed during development.

Read the last column first:

- **enforced at** — `prompt only` means a model is being asked to comply. That
  is not a boundary; it is an instruction. Those rows are the known holes.

The development measurements behind these rules were taken on particular tasks
and are not reproduced here. This file states each rule and its reason in
task-neutral words.

---

## A. What makes a cycle count

| rule | why | enforced at |
|---|---|---|
| A cycle has no score unless every judge named in `contract.json` returned, bound to the sealed artifact's exact hash | a cycle that scored itself must never outrank one a full panel examined | `validate.panel_complete` + assessor prompt |
| The hash a judge saw must be the hash of the bytes actually sealed | a judge that scored a different artifact has not scored this one, however complete the panel says it was | `validate.panel_complete`, `validate.sealed_hash_matches` |
| Exactly one seal per cycle | two seals for one cycle means nobody can say which was scored, and the cheapest route to a better score is to seal until one sticks | `validate.seal_is_new` (graph refuses a second seal) |
| A check runs at the stage where its evidence exists, and only a STRUCTURAL check may halt a cycle | a quality judgement promoted to a halt throws away good work: as HARD gates, `changes_were_named` + `losses_accounted` can reject a cycle that genuinely improved, when the panel issued one CLASS finding whose per-item evidence sat in the inputs file | `validate.HARD_AFTER_WORKER` / `SOFT_AFTER_WORKER` / `AFTER_PANEL` / `AFTER_RESOLVER` |
| `CANNOT_TELL` is never a pass | "nobody could look" and "nothing is wrong" are different facts; collapsing them is how a gate admits everyone | `validate.Result.passed` (only `OK` passes) |

## B. What may count as improvement

| rule | why | enforced at |
|---|---|---|
| Progress and plateau are read off `cyclecheck.py`'s verdict, never off a rubric | both rulers read the artifact the loop just wrote, so an honest rewording lifts both; a cycle that changes no answer can still show a rising driver score | `validate.gate_obeyed` + resolver prompt rule 3 |
| A verdict the gate cannot verify (`INVALID`/`UNAUDITABLE`) may not be carried past | an unreplayable rule is not an auditable improvement | `validate.gate_obeyed` |
| The gate reads a sealed `decisions.json`, never the deliverable's bytes | hashing the document would make **reformatting** count as progress | `cyclecheck.py` |
| A rule must be replayable: judgement goes in the **inputs**, not the operator | a rule whose operator describes reasoning cannot be re-run by anyone | `cyclecheck.replay`; worker prompt |

## C. The finding → change edge

| rule | why | enforced at |
|---|---|---|
| Every finding must NAME the items it affects; no class-wide changes (**observed, not enforced**) | this is the only place the loop can help or hurt itself: changes without item-specific evidence can introduce more errors than they fix while both rulers rise | `validate.changes_were_named`, **SOFT** -- written to `panel/kernel/v<N>.json` for the resolver to weigh, and it may overrule. It reports a COUNT (changed, named, not named) and never REJECT, or CANNOT_TELL when the panel uses none of the answer's item names. **Model-mediated, and must be reported that way** |
| A finding counts on ONE judge's demonstration — union, not a vote | a loop requiring reviewers to agree can discard real, correctly-fixed errors | assessor prompt only — **`prompt only`, a known hole** |
| A substring must not count as naming an item | `ITEM_0010` does not name `ITEM_001` | `validate.changes_were_named` (token-boundary regex) |
| Item ids that cannot be searched as tokens give `CANNOT_TELL`, not a pass | passing a cycle on a coincidental match is worse than admitting the check does not apply | `validate._SAFE_ID` |

## D. Revision, not rewriting

| rule | why | enforced at |
|---|---|---|
| Revise in place; copy untouched parts byte-identical | a rewrite reads as complete because prose is exactly what a rewrite preserves, so the loss cannot be felt; a loop re-sending whole documents can drop more fact-bearing tokens than it keeps while its own score rises every cycle | worker prompt + `validate.losses_accounted` |
| A seal must carry its dropped-fact-token list, even when empty | the field being **absent** is the failure; an explicit `[]` is the worker saying it looked | `validate.losses_accounted` |
| Each dropped token is restored or given a reason | an unexplained loss is a regression, not a revision | `validate.losses_accounted` |

## E. Separation of powers

| rule | why | enforced at |
|---|---|---|
| The assessor and judges never see the worker's reasoning | a panel the worker convened is not an independent one | graph builds each packet; worker dispatches nobody |
| Only the resolver's typed decision chooses the next edge | — | `graph.next_step`, `validate.resolver_decided` |
| The worker may not overrule the resolver | — | worker prompt + the graph owns the edge |
| `judge_correctness` may retrieve; `groundedness` and `completeness` may not | each lens must keep its own question. A lens that can go and find fresh support for a claim cannot report whether the claim was *traceable* | the three judge prompts — **`prompt only`, a known hole** |
| A retrieved fact must be recorded with a `project_id` and cited by `evidence_id` | a check nobody can repeat is not a finding | judge_correctness + assessor prompts — **`prompt only`, a known hole** |

## F. Continuity and cost

| rule | why | enforced at |
|---|---|---|
| The worker runs in ONE session, resumed every cycle | it must remember what it already tried, and edit rather than regenerate; a fresh worker each cycle can regenerate the deliverable and lose earlier gains | `graph.worker_node` passes the session; `dispatch.run_agent` resumes |
| A worker that reports no session id halts the run | without it every later cycle silently starts fresh, which looks like a normal run from outside | `graph.worker_node` |
| A resumed session id must match the one we asked to resume | — | `dispatch.run_agent`, `_SESSION_URL` |
| The cost meter must never report a confident zero | a meter that reads zero never trips a budget stop | `meter.read_tree` returns `measured=False` and withholds the total |
| Child sessions roll up into the parent | nested sessions hold much of the spend | `meter.read_tree` |
| The resolver owns the budget; a repair that cannot be paid for in full is not authorised | a repair applied to some affected items and not the rest leaves the artifact in a state nobody asked for | resolver prompt only — **`prompt only`, a known hole** |

### The closing turn and how to switch it off

After the loop decides to deliver, the last resolver's `fix_first` has had no worker turn. `finish_node` gives the
worker one more turn on it; the three judges read that version once; it ships only if the gate verdict is in
`CLOSING_OK` and the judges raise nothing critical or major, otherwise the run delivers as before. It is skipped, with
the reason written to `selection.json` (`closing_turn.skipped`), when the run halted, the resolver stopped or left no
`fix_first`, the last cycle changed nothing the gate counts, or the time limit leaves less than one worker turn.
`--no-closing` turns it off for a whole run (the run is then at most `--max-cycles` judged cycles) and records
`closing_enabled: false`. The closing version gets no outside check against the best version so far: open.

## G. Why the pump exists at all

| rule | why | enforced at |
|---|---|---|
| Cycle progression is a state transition, not a framework wake | a loop whose next cycle begins only because a wake notice happened to arrive progresses by accident | `graph.py` |
| A halted state must not walk into the next node | — | `graph.build` conditional edges |
| Retries live in Omnigent, not in both layers | two layers retrying one provider failure makes a single apparent node consume several agent turns, and the cost model stops being true | `dispatch.py` retries nothing, by design |

---

## A check nobody can pass

A gate the honest actor cannot satisfy kills a cycle in which the actor behaved correctly. Three forms seen in
development: a contract that froze judge names the bundle does not have (fixed in the instruction:
`graph.judges_of()` reads the names off disk and names them to the worker); a demanded field the judges' output
schema does not carry; and a check that looked for a reason under one key when the worker wrote it under another.

The lesson is not "write looser gates". In each case the fix was to compute the fact from the sealed records, or
to fix the instruction, and never to loosen the gate. Stated as a rule: **a refusal must name a reason the actor
could have acted on.**

## Holes, listed plainly

`prompt only` rules, ranked by what they cost if a model quietly failed to comply:

1. **Union-not-vote** (§C) -- if the assessor silently applied a majority rule, real findings would vanish and the loop would look clean.
2. **The finding -> change edge** (§C) -- model-mediated after the HARD/SOFT split.
3. **The cost gate** (§F) -- a partial repair reported as closed.
4. **Retrieved evidence must be recorded and cited** (§E) -- unreproducible findings entering the record.
5. **The retrieval split** (§E) -- groundedness quietly retrieving would make that lens stop measuring traceability.

Checks that *cannot* fail, and should not be presented as protection: `gate_obeyed` on cycle 1, since there is no
prior cycle to compare; `seal_is_new`, which is a filesystem convention rather than a check; and the cost gate.

Written as rules, with nothing in this build's tests touching them: `raise_bar` / phase transitions, the
two-consecutive-undo stop, the divergence alert, and `ledger_failures`. The honest report for each is "untested here".
