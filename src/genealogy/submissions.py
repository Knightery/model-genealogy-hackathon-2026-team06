"""Submit genealogy forecasts using the team's API key."""

import json
import os
from dataclasses import dataclass, field
from typing import Literal
from urllib.request import Request, urlopen

Capability = Literal["reasoning", "math", "IF", "agentic"]


@dataclass(frozen=True)
class AmountPrediction:
    mean: float
    variance: float | None = None


StudentPrediction = dict[str, float | dict[str, float | AmountPrediction]]


@dataclass(frozen=True)
class Scores:
    public_score: float
    private_score: float | None = None
    public_student_scores: dict[str, float] = field(default_factory=dict)


def _encode_amount(value: object) -> dict[str, float]:
    if not isinstance(value, AmountPrediction):
        raise TypeError(f"Cannot serialize {type(value).__name__} as a prediction")
    amount = {"mean": value.mean}
    if value.variance is not None:
        amount["variance"] = value.variance
    return amount


@dataclass
class DistillationPrediction:
    predictions: dict[str, StudentPrediction]

    def submit(
        self, *, dry_run: bool = True, idempotency_key: str | None = None
    ) -> Scores:
        """Get a public dry-run breakdown or record an official entry."""
        base_url = os.environ["GENEALOGY_SERVER_URL"].rstrip("/")
        url = f"{base_url}/v1/submissions"
        if dry_run:
            url += "?dry_run=true"
        body = json.dumps(self.predictions, default=_encode_amount, allow_nan=False)
        request = Request(
            url,
            data=body.encode(),
            headers={
                "Content-Type": "application/json",
                "User-Agent": "ModelGenealogyStarter/0.1.0",
            },
        )
        request.add_unredirected_header(
            "Authorization", f"Bearer {os.environ['TEAM_API_KEY']}"
        )
        if idempotency_key is not None and not dry_run:
            request.add_header("Idempotency-Key", idempotency_key)
        with urlopen(request, timeout=30) as response:
            result = json.load(response)
        if dry_run:
            return Scores(
                public_score=result["public_score"],
                public_student_scores=result["public_student_scores"],
            )
        return Scores(
            public_score=result["submission"]["public_score"],
            private_score=result["submission"]["private_score"],
        )
