import io
import json
import unittest
from unittest.mock import patch

from genealogy import (
    PRIVATE_MODELS,
    PUBLIC_MODELS,
    AmountPrediction,
    DistillationPrediction,
    Scores,
)


class SubmitTest(unittest.TestCase):
    def test_dry_run_is_the_default_and_official_entry_is_explicit(self):
        prediction = DistillationPrediction(
            {student.id: {} for student in PUBLIC_MODELS}
        )
        student = PUBLIC_MODELS[0]
        teacher_a, teacher_b, teacher_c = student.possible_teachers[:3]
        prediction.predictions[student.id][teacher_c] = 0.8
        prediction.predictions[student.id]["reasoning"] = {
            teacher_a: 1.0,
            teacher_b: AmountPrediction(mean=12.0),
            teacher_c: AmountPrediction(mean=4.0, variance=0.0),
        }
        expected = {student.id: {} for student in PUBLIC_MODELS}
        expected[student.id] = {
            teacher_c: 0.8,
            "reasoning": {
                teacher_a: 1.0,
                teacher_b: {"mean": 12.0},
                teacher_c: {"mean": 4.0, "variance": 0.0},
            },
        }
        env = {
            "GENEALOGY_SERVER_URL": "https://eval.example/",
            "TEAM_API_KEY": "test-key",
        }
        public_student_scores = {PUBLIC_MODELS[0].id: 60.0, PUBLIC_MODELS[1].id: 80.0}
        responses = [
            io.BytesIO(
                json.dumps(
                    {"public_score": 70, "public_student_scores": public_student_scores}
                ).encode()
            ),
            io.BytesIO(b'{"submission": {"public_score": 70, "private_score": 80}}'),
        ]
        with (
            patch.dict("os.environ", env),
            patch("genealogy.submissions.urlopen", side_effect=responses) as send,
        ):
            self.assertEqual(
                prediction.submit(),
                Scores(public_score=70, public_student_scores=public_student_scores),
            )
            dry_request = send.call_args.args[0]
            self.assertEqual(
                dry_request.full_url, "https://eval.example/v1/submissions?dry_run=true"
            )
            self.assertEqual(dry_request.get_header("Authorization"), "Bearer test-key")
            self.assertEqual(json.loads(dry_request.data), expected)

            prediction.predictions.update(
                {student.id: {} for student in PRIVATE_MODELS}
            )
            scores = prediction.submit(dry_run=False, idempotency_key="example")
            self.assertEqual(scores, Scores(public_score=70, private_score=80))
            official_request = send.call_args.args[0]
            self.assertEqual(
                official_request.full_url, "https://eval.example/v1/submissions"
            )
            self.assertEqual(official_request.get_header("Idempotency-key"), "example")
            expected.update({student.id: {} for student in PRIVATE_MODELS})
            self.assertEqual(json.loads(official_request.data), expected)
