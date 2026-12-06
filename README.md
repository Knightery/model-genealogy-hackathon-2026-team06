# Team 5: model genealogy from weights

Two entries, two write-ups. Each write-up is mostly figures and takes about a minute to read.

| Entry | Private | Public | Write-up |
| --- | --- | --- | --- |
| Reference-based, weight space (students compared with their base and relatives) | **100.0** (97.22 on the first submission, before any score feedback) | 100.0 | [WRITEUP.md](WRITEUP.md) |
| Isolation (one checkpoint alone, no base, no other student) | **96.81** | 98.75 | [WRITEUP_ISOLATION.md](WRITEUP_ISOLATION.md) |

The isolation rule was frozen and run once on 8 checkpoints it had never seen: 92.49, against 91.57 for the
same rule on the challenge students.

[![Reference-based summary](docs/img/00-summary.png)](WRITEUP.md)

[![Isolation summary](docs/img/iso-00-summary.png)](WRITEUP_ISOLATION.md)

Code: [`code/`](code/) (one folder per analysis lane; `code/agents/Final/pipeline.py` is the isolation
pipeline). Figures: `python docs/make_figures.py`.

---

# Model genealogy starter

Workspace for the Constellation Model Genealogy Hackathon. Use
[WRITEUP.md](WRITEUP.md) to record your method and results.

## Quick start

`PUBLIC_MODELS` and `PRIVATE_MODELS` list student metadata, and `STUDENT_MODELS`
looks it up by ID. Each entry lists its allowed teacher IDs and pins a Hugging
Face checkpoint revision. Check the [live challenge manifest](https://llmgenealogy.com/v1/challenge)
for the official roster, allowed teachers, and submission deadline.

| Teacher ID | Model |
| --- | --- |
| `large` | Mistral Large 4 |
| `beam` | Beam |
| `inkling` | Inkling 2 Small |
| `muse` | Muse Spark Open |
| `ergo` | Ergo |
| `maverick` | Llama 4 Maverick |
| `large3` | Mistral Large 3 |
| `llama405` | Llama 3.1 405B Instruct |
| `nemotron` | NVIDIA Nemotron 3 Ultra |

Public `answer_key.json` files are available on each public checkpoint's
Hugging Face `main` branch.

On your assigned node, install the locked environment and list the checkpoints.

```sh
uv sync --locked --python 3.11
uv run --locked chat.py --list
```

Use `uv run --locked chat.py <student-id>` to chat with an inference-ready
checkpoint. Entries marked `weights only` are available for direct weight
analysis and require your own loader for inference.

Set `TEAM_API_KEY` to your team's key in your environment and run the example.
It loads one pinned public checkpoint, asks it which model it identifies as,
and submits a dry run with a reasoning guess for its chosen teacher.

```sh
export GENEALOGY_SERVER_URL=https://llmgenealogy.com
uv run --locked example.py
```

```python
from genealogy import PRIVATE_MODELS, PUBLIC_MODELS, AmountPrediction, DistillationPrediction

prediction = DistillationPrediction({student.id: {} for student in PUBLIC_MODELS})
student = PUBLIC_MODELS[0]
teacher_a, teacher_b = student.possible_teachers[:2]
prediction.predictions[student.id]["reasoning"] = {
    teacher_a: 0.8,
    teacher_b: AmountPrediction(mean=12.0, variance=4.0),
}
preview = prediction.submit()
print(preview.public_score, preview.public_student_scores)

prediction.predictions.update({student.id: {} for student in PRIVATE_MODELS})
official = prediction.submit(dry_run=False)
print(official.public_score, official.private_score)
```

For a teacher-wide guess, set `prediction.predictions[student.id][teacher_id] = 1.0`
to fill all four capabilities for that teacher. You can use any probability from
0 to 1. A capability-specific forecast overrides the teacher-wide guess for
that capability. Token estimates go under a capability.

Use `reasoning`, `math`, `IF`, or `agentic` for capabilities. A cell can be a
probability from 0 to 1 or an `AmountPrediction` with a mean in millions of
tokens and an optional variance in squared millions of tokens. Omitted cells
default to zero. Dry runs accept any subset of public students, including a
single student, and return scores for that subset without using a submission slot. Official entries
require every student, and an empty object is valid for any student. A cooldown
response raises `HTTPError` with status 429 and a `Retry-After` header. To retry
an official request safely after a connection error, pass the same
`idempotency_key` to both attempts.

## Development

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and set up
the locked Python environment and local Git hooks:

```sh
uv sync --locked --python 3.11
uv run --locked pre-commit install --hook-type pre-commit --hook-type pre-merge-commit
```

The hooks run `ty` for commits and merge commits. GitHub Actions runs Ruff,
`ty`, and the submission client test on pushes and pull requests.

```sh
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked ty check --error-on-warning
uv run --locked python -m unittest discover -s tests
```
