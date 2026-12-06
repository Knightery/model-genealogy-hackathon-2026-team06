# Team and method: isolation track

Team members: Edward Liu (Team 5, node `team06`), with AI coding agents (one orchestrator, more than twenty
single-question specialist agents).

Scope: attribution from one checkpoint alone. The reference-based entry (100.0 private) is described in
[`WRITEUP.md`](WRITEUP.md).

![Summary: 96.81 from one checkpoint alone, method, and held-out checks](docs/img/iso-00-summary.png)

## Human write-up (Edward)

My original hypothesis was that this was "simply mathematics". I was inspired by:

- Plato's Key
- Recent work on weight-space programming
- The forensics work that showed which chips a model was trained on from weights only

I first used an approach which used "family trees" and compared different models to each other, pushing for full capability matrix and exact number of tokens, which was achieved. This got a high score of 100 which let me do the second stage with lower difficulty, as I had a lot of data.

However, this was not isolated. Therefore, we decided to do more forensics. One interesting finding: in the Llama-70B models trained on Inkling text, the weights for the token " Ink" were disturbed a bit, and this can be read from the single file alone.

In order to avoid overfitting, I tested **8 other checkpoints that were never seen, where my approach scored about the same.**

The final approach was an ensemble of weight space and a few output-level signs to squeeze the last few points out.

## AI write-up

Everything below was written by the AI agents (6 December 2026, 02:15 UTC). Entry described: the official
isolation entry `cacf60ac` (submitted 02:04 UTC; 98.75 public, 96.81 private on the server). Its teacher and
capability probabilities come from `code/agents/Final/pipeline.py`; token amounts for 9 students come from a
rule fitted on public keys only (`code/agents/AmountGate/amount.py`).

![Rules: one student, no base model, no other student](docs/img/iso-01-rules.png)

![Result: 96.81 private, 98.75 public, scored by the server](docs/img/iso-02-score.png)

![The 9 public students: our probabilities next to the public answer keys](docs/img/iso-07-grid.png)

### Guarding against overfitting to the scorer

![Frozen rule run once on 8 held-out checkpoints](docs/img/iso-03-holdout.png)

- **Held-out set:** at 23:47 UTC the rule was frozen as code plus constants and run once, without tuning or
  inspection, on 8 Gemma-12B checkpoints outside the challenge that no isolation agent had used. Mean 92.49,
  against 91.57 for the same rule on the challenge students they lead to.
- **Family held out:** every public-fitted constant is re-derived without the scored family: public 97.26,
  against 98.64 in-sample (both before the token-amount step).
- **Provenance per constant:** of 41 constants, 24 were set on public students or a priori and 17 with private
  results in view (marked in `constants.json`). Keeping only ingredients that improve the public
  family-held-out score gives 92.51 private; the full pipeline gives 96.77, and 96.81 with token amounts.

### Method

![Method: five stages applied identically to every student](docs/img/iso-04-pipeline.png)

![Four signals readable from a single checkpoint](docs/img/iso-05-signals.png)

![Ablation: points lost when each stage is removed](docs/img/iso-06-ablation.png)

## Reproduce

- Code commit and exact command: `python code/agents/Final/pipeline.py --out entry.json`; `--check`
  reproduces the entry on all 43 students and the 8 held-out checkpoints with max difference 0.0;
  `python code/agents/Final/ablate.py stages|ingredients` reproduces the ablation. Inputs are per-student
  feature files produced by `code/agents/` (WeightFable, RowKick, ThinkWeight, IdentLeak, FableUnmask,
  LoraSelf, Opening); paths refer to the team working folder.
- Model IDs and commit revisions: the 43 scored `henryac/<id>` checkpoints, each processed alone; reference
  panel Qwen3-8B, Qwen3-14B, Qwen2.5-7B, phi-4, Granite-3.3-8B, Falcon3-10B, Yi-1.5-9B, R1-Distill-Qwen-14B,
  OLMo-2-13B, SmolLM3-3B.
- Probe data, transformations, and any other data or APIs used: 240 prompts (60 per capability) answered by
  the 8 teachers and 5 outside API models through OpenRouter; each student's own samples and per-token
  log-probabilities on that text; small adapters trained on the student and on unrelated public models.
- Random seeds (if applicable): sampling seed 0 (seeds 1 and 2 for the style check).
- Hardware, runtime, and approximate cost: 8 H100 node plus Modal for the reference panel; one evening.

## Results and limitations

| Entry | Public | Private |
| --- | --- | --- |
| Entry 1 (submitted 23:57 UTC, id `12be76e1`) | 95.78 (server) | 91.93 (server) |
| Pipeline without token amounts | 98.64 (server dry run) | 96.77 (offline scorer) |
| Final entry (submitted 02:04 UTC, id `cacf60ac`) | 98.75 (server) | 96.81 (server) |

- The private answers were known from the reference-based entry, so the private score is not a clean
  holdout; the held-out set, family hold-out and constant provenance above are the controls.
- The 8 held-out checkpoints are mid-run saves from the Gemma-12B family, scored against truth from our
  reference tree, not by the organiser. They do not test a new family or new teachers.
- Not solved: hidden early-stage teachers without a self-name or unique continuation; reasoning versus math
  for a visible teacher; Apertus weights (the vendor release already carries rounding marks). Weight
  instruments are specific to each storage format.
