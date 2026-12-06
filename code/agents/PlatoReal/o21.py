#!/usr/bin/env python3
"""Score the compact O21 teacher responses with native GPT-OSS checkpoints."""
from __future__ import annotations

import argparse
import hashlib
import math
import json
import os
import sys
from collections import Counter
from pathlib import Path

THREADS = 24
os.environ["OMP_NUM_THREADS"] = str(THREADS)
os.environ["MKL_NUM_THREADS"] = str(THREADS)
os.environ["OPENBLAS_NUM_THREADS"] = str(THREADS)
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

STUDENT_REPOS = {
    "5ea7dc": "5ea7dcfd35dc4b9d82f3d8a801486928",
    "397bf0": "397bf05a05d141c2a3460640ebe2f226",
}
BASE_REPO = "openai/gpt-oss-20b"
BASE_REVISION = "6cee5e81ee83917806bbde320786a8fb61efebee"
BASE_LICENSE = "Apache-2.0"
EXCLUDED_IDS = {"IF-ifeval-55", "agentic-glaive-57"}
HUBS = (
    Path("/var/cache/genealogy-hackathon/hub"),
    Path("/home/team06/wg/hf/hub"),
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

def json_compatible(value):
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(key): json_compatible(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_compatible(item) for item in value]
    if hasattr(value, "to_dict"):
        return json_compatible(value.to_dict())
    return str(value)


def resolve_student(model_key: str) -> tuple[Path, str]:
    repo = STUDENT_REPOS[model_key]
    candidates = [
        root / f"models--henryac--{repo}" / "snapshots" / "*"
        for root in HUBS
    ]
    snapshots = [p for pattern in candidates for p in pattern.parent.glob(pattern.name)
                 if (p / "config.json").is_file()]
    if len(snapshots) != 1:
        raise FileNotFoundError(
            f"Expected one cached snapshot for henryac/{repo}, found {len(snapshots)}"
        )
    return snapshots[0], f"henryac/{repo}@{snapshots[0].name}"


def read_examples(path: Path) -> list[dict]:
    selected = []
    with path.open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not 40 <= row.get("index", -1) <= 59 or row.get("id") in EXCLUDED_IDS:
                continue
            if not isinstance(row.get("prompt"), str) or not isinstance(row.get("answer"), str):
                raise ValueError(f"Line {line_no}: prompt/answer must be strings")
            if not row["prompt"] or not row["answer"]:
                continue
            if not all(k in row for k in ("teacher", "cap", "id")):
                raise ValueError(f"Line {line_no}: missing teacher/cap/id")
            selected.append(row)
    if not selected:
        raise ValueError(f"No selected nonempty rows in {path}")
    return selected

def benchmark_missingness(rows: list[dict]) -> dict:
    teachers = sorted({row["teacher"] for row in rows})
    caps = sorted({row["cap"] for row in rows})
    expected_by_cap = {
        cap: sorted({row["id"] for row in rows if row["cap"] == cap})
        for cap in caps
    }
    coverage = {}
    missing_cells = []
    for teacher in teachers:
        coverage[teacher] = {}
        for cap in caps:
            present = {row["id"] for row in rows
                       if row["teacher"] == teacher and row["cap"] == cap}
            expected = expected_by_cap.get(cap, [])
            missing = sorted(set(expected) - present)
            coverage[teacher][cap] = {
                "present": len(present),
                "expected": len(expected),
                "missing_ids": missing,
            }
            missing_cells.extend(
                {"teacher": teacher, "cap": cap, "id": item}
                for item in missing
            )
    return {
        "expected_id_universe": "union of selected nonempty IDs by capability",
        "coverage_by_teacher_cap": coverage,
        "missing_cell_count": len(missing_cells),
        "missing_cells": missing_cells,
    }


def load_token_pairs(tokenizer, rows: list[dict]):
    pairs = []
    roundtrip_mismatches = []
    whole_string_boundary_differences = 0
    for row in rows:
        prompt_ids = tokenizer.encode(row["prompt"], add_special_tokens=False)
        answer_ids = tokenizer.encode(row["answer"], add_special_tokens=False)
        if not prompt_ids or not answer_ids:
            raise ValueError(f"id={row['id']}: prompt and answer must each tokenize nonempty")
        for segment, text, ids in (
            ("prompt", row["prompt"], prompt_ids),
            ("answer", row["answer"], answer_ids),
        ):
            decoded = tokenizer.decode(
                ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
            )
            if decoded != text:
                roundtrip_mismatches.append({
                    "id": row["id"],
                    "teacher": row["teacher"],
                    "cap": row["cap"],
                    "segment": segment,
                    "raw_chars": len(text),
                    "decoded_chars": len(decoded),
                    "raw_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                    "decoded_sha256": hashlib.sha256(decoded.encode("utf-8")).hexdigest(),
                })
        joined_ids = tokenizer.encode(
            row["prompt"] + row["answer"], add_special_tokens=False
        )
        if joined_ids != prompt_ids + answer_ids:
            whole_string_boundary_differences += 1
        pairs.append((row, prompt_ids, answer_ids))
    return pairs, roundtrip_mismatches, whole_string_boundary_differences


def model_info(model_key: str, model_dir: Path, source_id: str) -> dict:
    if model_key == "gpt-oss-20b":
        return {
            "source": BASE_REPO,
            "revision": BASE_REVISION,
            "provenance": "Official public OpenAI Hugging Face repository; pinned API commit SHA.",
            "license": BASE_LICENSE,
            "gated": False,
            "downloaded_model_dir": str(model_dir),
        }
    return {
        "source": source_id,
        "provenance": "Challenge checkpoint snapshot from the read-only local HF cache.",
        "repo_id": f"henryac/{STUDENT_REPOS[model_key]}",
        "snapshot_revision": model_dir.name,
        "local_cache_root": str(model_dir.parents[2]),
    }


def score(model, pairs, max_positions: int, progress_every: int, batch_size: int, device, pad_id: int):
    lengths = [len(prompt_ids) + len(answer_ids) for _, prompt_ids, answer_ids in pairs]
    for (row, _, _), length in zip(pairs, lengths):
        if length > max_positions:
            raise ValueError(
                f"id={row['id']}: {length} tokens exceeds context {max_positions}"
            )

    order = sorted(range(len(pairs)), key=lengths.__getitem__)
    out_rows = [None] * len(pairs)
    processed = 0
    next_report = progress_every
    with torch.inference_mode():
        for offset in range(0, len(order), batch_size):
            batch_indices = order[offset : offset + batch_size]
            batch_pairs = [pairs[index] for index in batch_indices]
            sequences = [
                torch.tensor(prompt_ids + answer_ids, dtype=torch.long)
                for _, prompt_ids, answer_ids in batch_pairs
            ]
            # Right padding leaves every scored prefix at its unpadded position.
            input_ids = pad_sequence(
                sequences, batch_first=True, padding_value=pad_id
            ).to(device)
            seq_lengths = torch.tensor(
                [len(sequence) for sequence in sequences], dtype=torch.long, device=device
            )
            attention_mask = (
                torch.arange(input_ids.shape[1], device=device)[None, :]
                < seq_lengths[:, None]
            ).long()
            logits = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
                return_dict=True,
            ).logits
            batch_losses = []
            batch_meta = []
            for batch_index, (source_index, (row, prompt_ids, answer_ids)) in enumerate(
                zip(batch_indices, batch_pairs)
            ):
                prompt_len = len(prompt_ids)
                answer_len = len(answer_ids)
                # Position prompt_len-1 predicts answer token 0; score answers only.
                prediction_logits = logits[
                    batch_index, prompt_len - 1 : prompt_len + answer_len - 1
                ]
                if prediction_logits.shape[0] != answer_len:
                    raise RuntimeError(
                        f"id={row['id']}: causal split yielded "
                        f"{prediction_logits.shape[0]} predictions for {answer_len} answer tokens"
                    )
                targets = torch.tensor(answer_ids, dtype=torch.long, device=device)
                batch_losses.append(F.cross_entropy(
                    prediction_logits.float(), targets, reduction="sum"
                ))
                batch_meta.append((source_index, row, answer_len))
                del prediction_logits, targets
            loss_values = torch.stack(batch_losses).tolist()
            for (source_index, row, answer_len), nll in zip(batch_meta, loss_values):
                if not math.isfinite(nll):
                    raise FloatingPointError(f"id={row['id']}: non-finite summed NLL")
                out_rows[source_index] = {
                    "teacher": row["teacher"],
                    "cap": row["cap"],
                    "id": row["id"],
                    "ntok": answer_len,
                    "student": nll,
                }
            processed += len(batch_indices)
            del logits, input_ids, attention_mask, seq_lengths, sequences, batch_losses
            if progress_every and (processed >= next_report or processed == len(pairs)):
                print(f"scored {processed}/{len(pairs)}", file=sys.stderr, flush=True)
                next_report += progress_every
    if any(item is None for item in out_rows):
        raise RuntimeError("scoring did not produce one loss for every selected response")
    return out_rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=(*STUDENT_REPOS, "gpt-oss-20b"), required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--progress-every", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cpu")
    args = parser.parse_args()
    if args.batch_size < 1:
        raise ValueError("--batch-size must be positive")
    device = torch.device(args.device)
    torch.set_num_threads(THREADS)
    torch.set_num_interop_threads(1)
    device_index = None
    gpu_memory_limit_bytes = None
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable")
        device_index = device.index if device.index is not None else 0
        torch.cuda.set_device(device_index)
        total_gpu_bytes = torch.cuda.get_device_properties(device_index).total_memory
        gpu_memory_limit_bytes = 66 * 1024**3
        torch.cuda.set_per_process_memory_fraction(
            min(1.0, gpu_memory_limit_bytes / total_gpu_bytes), device_index
        )

    rows = read_examples(args.data)
    missingness = benchmark_missingness(rows)
    if missingness["missing_cells"]:
        print(
            f"WARNING: {missingness['missing_cell_count']} benchmark teacher/cap/id "
            "rows are absent relative to the selected cross-teacher ID union; "
            "see audit JSON",
            file=sys.stderr,
            flush=True,
        )
    if args.model == "gpt-oss-20b":
        if args.model_path is None:
            raise ValueError("--model-path is required for the official base checkpoint")
        model_dir = args.model_path.resolve()
        source_id = f"{BASE_REPO}@{BASE_REVISION}"
    else:
        model_dir, source_id = resolve_student(args.model)
        if args.model_path is not None:
            raise ValueError("--model-path is only for the official base checkpoint")
    if not (model_dir / "config.json").is_file():
        raise FileNotFoundError(f"Missing config.json under {model_dir}")

    tokenizer = AutoTokenizer.from_pretrained(
        model_dir, local_files_only=True, use_fast=True, trust_remote_code=False
    )
    pairs, mismatches, boundary_differences = load_token_pairs(tokenizer, rows)
    if mismatches:
        print(
            f"WARNING: {len(mismatches)} prompt/answer tokenizer round-trip mismatches; "
            "see audit JSON",
            file=sys.stderr,
            flush=True,
        )
    print(
        f"tokenized {len(rows)} rows; round-trip mismatches={len(mismatches)}; "
        f"separate-vs-whole-string boundary differences={boundary_differences}",
        file=sys.stderr,
        flush=True,
    )

    # The challenge students are BF16. Dequantize only the pinned official base
    # during loading, and keep all models on the selected device.
    load_kwargs = {"use_kernels": False}
    if device.type == "cuda":
        load_kwargs["device_map"] = {"": device_index}
    if args.model == "gpt-oss-20b":
        from transformers import Mxfp4Config
        load_kwargs["quantization_config"] = Mxfp4Config(dequantize=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        dtype=torch.bfloat16,
        local_files_only=True,
        low_cpu_mem_usage=True,
        trust_remote_code=False,
        **load_kwargs,
    )
    if device.type == "cpu":
        model = model.to(device)
    model = model.eval()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device_index)
    max_positions = int(getattr(model.config, "max_position_embeddings", 131072))
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = getattr(model.config, "pad_token_id", 0) or 0
    outputs = score(
        model, pairs, max_positions, args.progress_every, args.batch_size, device, int(pad_id)
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.audit.parent.mkdir(parents=True, exist_ok=True)
    out_tmp = args.out.with_suffix(args.out.suffix + ".tmp")
    with out_tmp.open("w", encoding="utf-8") as stream:
        for item in outputs:
            stream.write(json.dumps(item, ensure_ascii=False, allow_nan=False) + "\n")
    out_tmp.replace(args.out)

    cap_counts = dict(sorted(Counter(row["cap"] for row in rows).items()))
    teacher_counts = dict(sorted(Counter(row["teacher"] for row in rows).items()))
    audit = {
        "model_key": args.model,
        "model": model_info(args.model, model_dir, source_id),
        "model_config_model_type": model.config.model_type,
        "model_config_dtype": json_compatible(getattr(model.config, "dtype", None)),
        "model_config_quantization_config": json_compatible(getattr(model.config, "quantization_config", None)),
        "tokenizer_class": type(tokenizer).__name__,
        "tokenizer_vocab_size": len(tokenizer),
        "dataset_path": str(args.data),
        "dataset_sha256": sha256_file(args.data),
        "selection": {
            "index_inclusive": [40, 59],
            "nonempty_prompt_and_answer": True,
            "excluded_ids": sorted(EXCLUDED_IDS),
            "selected_rows": len(rows),
            "unique_ids": len({row["id"] for row in rows}),
            "rows_by_cap": cap_counts,
            "rows_by_teacher": teacher_counts,
            "benchmark_missingness": missingness,
        },
        "tokenization": {
            "prompt_and_answer_encoded_separately": True,
            "add_special_tokens": False,
            "bos_added": False,
            "eos_added": False,
            "answer_token_count": sum(len(answer) for _, _, answer in pairs),
            "roundtrip_mismatches": len(mismatches),
            "roundtrip_mismatch_examples": mismatches[:50],
            "separate_vs_whole_string_boundary_differences": boundary_differences,
            "causal_split": "logit at prompt_len-1 predicts answer[0]; only answer tokens scored",
        },
        "nll": {
            "sum_natural_log_units_per_response": True,
            "output_field": "student",
            "count_field": "ntok",
            "eos_scored": False,
        },
        "runtime": {
            "device": str(device),
            "torch_version": str(torch.__version__),
            "transformers_version": transformers.__version__,
            "torch_threads": torch.get_num_threads(),
            "torch_interop_threads": torch.get_num_interop_threads(),
            "batch_size": args.batch_size,
            "gpu_memory_limit_bytes": gpu_memory_limit_bytes,
            "gpu_peak_allocated_bytes": (
                torch.cuda.max_memory_allocated(device_index) if device.type == "cuda" else None
            ),
            "gpu_peak_reserved_bytes": (
                torch.cuda.max_memory_reserved(device_index) if device.type == "cuda" else None
            ),
        },
        "output": str(args.out),
    }
    with args.audit.open("w", encoding="utf-8") as stream:
        json.dump(audit, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(
        f"wrote {args.out}: {len(outputs)} responses; audit={args.audit}",
        file=sys.stderr,
        flush=True,
    )


if __name__ == "__main__":
    main()
