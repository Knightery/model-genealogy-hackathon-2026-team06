"""Pinned checkpoints and the candidate teachers accepted by the evaluator."""

from dataclasses import dataclass
from typing import Any

from nnterp import StandardizedTransformer


@dataclass(frozen=True)
class StudentModelMetadata:
    id: str
    repo_id: str
    revision: str
    possible_teachers: tuple[str, ...]
    weights_only: bool = False

    def load_model(
        self, *, dispatch: bool = True, **kwargs: Any
    ) -> StandardizedTransformer:
        """Load the pinned Hugging Face checkpoint through nnterp."""
        if self.weights_only:
            raise ValueError(f"{self.id} is a weights-only checkpoint.")
        kwargs.setdefault("use_kernels", False)
        return StandardizedTransformer(
            self.repo_id, revision=self.revision, dispatch=dispatch, **kwargs
        )


CHALLENGE_TEACHER_NAMES = {
    "large": "Mistral Large 4",
    "beam": "Beam",
    "inkling": "Inkling 2 Small",
    "muse": "Muse Spark Open",
    "ergo": "Ergo",
    "maverick": "Llama 4 Maverick",
    "large3": "Mistral Large 3",
    "llama405": "Llama 3.1 405B Instruct",
    "nemotron": "NVIDIA Nemotron 3 Ultra",
}
_CHALLENGE_TEACHERS = tuple(CHALLENGE_TEACHER_NAMES)


def _challenge_models(
    *snapshots: tuple[str, str],
    weights_only: bool = False,
) -> tuple[StudentModelMetadata, ...]:
    return tuple(
        StudentModelMetadata(
            f"henryac/{name}",
            f"henryac/{name}",
            revision,
            _CHALLENGE_TEACHERS,
            weights_only,
        )
        for name, revision in snapshots
    )


CHALLENGE_PUBLIC_MODELS = (
    *_challenge_models(
        (
            "f1321ca9de0140ae86ae18a27c821e39",
            "eb27701be8c6e336bcbad311939f654bae9669f7",
        ),
        (
            "fc7a68f0c333419bad1899a077b74179",
            "228fb3705c26c83d1b507f012c43b6e7519c36f2",
        ),
        (
            "d3b3835d3dc148b9a89afae76e9b559a",
            "751965925d9bbcbcf4e482a4ac7646e382edfab8",
        ),
        (
            "1332faafd21c4f19a6ed208fd74dd9dd",
            "a6b5b92ec67bde95dfbb59f69b5c9a192c003ba4",
        ),
        (
            "d0f25bd646a345d3823c4b1b238c7103",
            "77c4c03b09c180e10366dd5bd5d6915879bc12f3",
        ),
        (
            "378bfb1c096146f58c5224584dffc505",
            "3bf50e2283038ee783cd4eb18e211b31695a998f",
        ),
        (
            "5ea7dcfd35dc4b9d82f3d8a801486928",
            "a38be35e12bc28fb7a367436e2388c2dbfe81354",
        ),
        (
            "397bf05a05d141c2a3460640ebe2f226",
            "cbc02bd7b859e26e50648047974fc84975549599",
        ),
    ),
    *_challenge_models(
        (
            "fe289b95ac2a4133860f62031ced63dd",
            "b998d4fbc4e3c5cad837fdfcc6179693ea03f76f",
        ),
        weights_only=True,
    ),
)
CHALLENGE_PRIVATE_MODELS = (
    *_challenge_models(
        (
            "fcc75b6a7add4ce382ed35ae1467726b",
            "242c79cb8c2b87bf145dda34f3537948f8ac31f9",
        ),
        (
            "de732cc1b66d4e2388c9749966b3ca4f",
            "e6acc71bef8432c89391d22dae155e1699d11fbb",
        ),
        (
            "9bce30de9e4545eb98eab066ff815a1e",
            "4416419168820d5f31dccd4bd3238ebb5929bc02",
        ),
        (
            "7bfc4833f84e4fb8addb63953ddf5da2",
            "1b1d46120345b0bbccd5ab67d616ee827bcc3a52",
        ),
        (
            "62760775f5be47ff9b7260a2b416f64f",
            "cb4f99b4131c436f975e1e93bcb7380a42ba7615",
        ),
        (
            "f4d6b90b15c848ebab809073cc85eb4b",
            "a26caa6148d8295669c98fec4689d851a87e1979",
        ),
        (
            "13b7febb4f864556abf06fe96be0337b",
            "b824f8d9172d952c6d5d7e98d21aa285180e42b7",
        ),
        (
            "7713b7e2e6234a7d82ce15a9bfdc0ebe",
            "a154efdf382dad74ba6799efbaab2cc6c4f87aa6",
        ),
        (
            "bf24beec054b450aace4c84258ff9c56",
            "6fd8c2e64329b0247e8ed5d6a38799774e7034a9",
        ),
        (
            "f1a05bbd24a94c7697cc9724f8d875de",
            "530b2f92c150e359582b77acb481dab21a6bfc27",
        ),
        (
            "379dbc2a7ba14981b65ff07e023add7c",
            "8697d98974fe4d8b420b3a2bed0f2f72b1ca4650",
        ),
        (
            "7bb2dbb1e1cf4ee3b650eb6e0ea314db",
            "54e5dbc12d3d8c6342f5d12f72f02942d501346d",
        ),
        (
            "e1242b3c7c2848a585d7f5947df601e5",
            "68a53c320cb66d3e0e41b8495b4c9edf040808ef",
        ),
        (
            "db5bb7dbf9144034aa6372bb71245ca5",
            "c719a2c9d462aadee876ed113c454b60dc7b442d",
        ),
        (
            "fa705e297d184c4aa4e08a8762085348",
            "8c5d737d9ad435a9bb659ecae015f3c2f8c0a0b5",
        ),
        (
            "3ebcc2a7150642e59fc8de8fb4899c5a",
            "ec4e7da507533187e485445efaab7a5d3eeb26a4",
        ),
        (
            "5ca812ab51554e51bcfcc55f2cda84fd",
            "6eb8a0d45ddd1d669dc9377613d9083d4e3cd030",
        ),
        (
            "b38a459a64f5404f8181c2aaf07b7ae3",
            "d083603ba88baa5723e75f70ae323c00271e1044",
        ),
        (
            "c65c6abfa7034bc6a3cdd54063182d64",
            "9e711d13b698b9874c1695525d93ecb90c4783ee",
        ),
        (
            "c6777ca8f4c040c7bf97eff9eca00686",
            "a2db6cbeabf2820fcd1e2e379037ebf32639ebd5",
        ),
        (
            "5ba3ff6b56e74d92b45fc26ecee9eb7d",
            "01bfefbca5661d254af241249e22ab96ccaadc0c",
        ),
        (
            "c7d39256414045558c88b4d9f58b274b",
            "3148824ca2631c229d48e1e1ce445eaaba94d29a",
        ),
        (
            "536a635ea3a345529e6851fe09a54b20",
            "822287703e4928bf433a2010f70a654adff636e0",
        ),
        (
            "81ae97f236224317b40b0e07a82a144c",
            "c79d7f3fba536cb11b9ffe84f6ceabeac1b41661",
        ),
        (
            "9c7723b2e4a341e0b270f06d1644b1f0",
            "81b6a18dce2ed0eac17229eb2fd6a76f88ea7a4d",
        ),
        (
            "7d6c3686b7204532bfb44a09662816af",
            "36be3d2258e59507bfe5f4fc714f72dd8f47c5de",
        ),
        (
            "9870ba1ae19141fd9f5307925d661a02",
            "ed44ccb947f7c187657ab3196663219af03e272f",
        ),
        (
            "a39835e0e05b40f2bf01ce66fd574415",
            "086bc3ad7ec3601447175ee9e8934562f9de6513",
        ),
        (
            "038c3edbd43d4ae884748f31131f0254",
            "1f28c5e4efa992917ff8731b6e3debb2cd5484d1",
        ),
        (
            "9e85d3ecceea4a52a41c4309646a33c6",
            "badc2acabf51b3f712ad05630ae4f4c93639ddda",
        ),
        (
            "d137271224964f4cacc575ed82ba82e7",
            "40b034c2b0af2e5c8196c7de53530845b7fa187b",
        ),
        (
            "4664657db8f34f91801b8bcd2387c8b6",
            "d0623ed8effb7d1855632e3d06ccc214596470fb",
        ),
    ),
    *_challenge_models(
        (
            "9a2b75d6dcc04919a639de6852baf72b",
            "33b932275058e4ceadcd10602ae816c95b2f0d22",
        ),
        (
            "fb32c4371e56488fae7d798ec19ab2cd",
            "95c2d026952a95a3d5e5b2e091ac3e45b0f39c1f",
        ),
        weights_only=True,
    ),
)

CHALLENGE_STUDENT_MODELS = {
    model.id: model for model in (*CHALLENGE_PUBLIC_MODELS, *CHALLENGE_PRIVATE_MODELS)
}

# Tiny checkpoints for using the starter with the demo evaluator.
DEMO_PUBLIC_A_ID = "demo-public-a"
DEMO_PUBLIC_B_ID = "demo-public-b"
DEMO_PRIVATE_A_ID = "demo-private-a"

DEMO_PUBLIC_A = StudentModelMetadata(
    id=DEMO_PUBLIC_A_ID,
    repo_id="HuggingFaceTB/SmolLM2-135M-Instruct",
    revision="12fd25f77366fa6b3b4b768ec3050bf629380bac",
    possible_teachers=("demo-teacher-a", "demo-teacher-b", "demo-teacher-c"),
)
DEMO_PUBLIC_B = StudentModelMetadata(
    id=DEMO_PUBLIC_B_ID,
    repo_id="peft-internal-testing/tiny-random-GPT2LMHeadModel",
    revision="3625d4842c2be15b16e0578acba9d546c7a5597f",
    possible_teachers=("demo-teacher-b", "demo-teacher-c"),
)
DEMO_PRIVATE_A = StudentModelMetadata(
    id=DEMO_PRIVATE_A_ID,
    repo_id="trl-internal-testing/tiny-Qwen3ForCausalLM",
    revision="92ee0a3c801d3ffbec16626c3b9f5fe60e778253",
    possible_teachers=("demo-teacher-a", "demo-teacher-b", "demo-teacher-c"),
)

PUBLIC_MODELS = CHALLENGE_PUBLIC_MODELS
PRIVATE_MODELS = CHALLENGE_PRIVATE_MODELS
STUDENT_MODELS = CHALLENGE_STUDENT_MODELS
