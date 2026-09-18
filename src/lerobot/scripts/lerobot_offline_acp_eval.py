#!/usr/bin/env python

# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Run a read-only ACP policy sanity check on frames from a local LeRobot dataset."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np


def select_stratified_indices(
    *,
    task_indices: np.ndarray,
    success_labels: np.ndarray,
    interventions: np.ndarray,
    num_samples: int,
    seed: int,
) -> np.ndarray:
    """Select unique row positions while covering every available stratum when possible."""
    arrays = (task_indices, success_labels, interventions)
    if any(np.asarray(values).ndim != 1 for values in arrays):
        raise ValueError("Stratification inputs must be rank-1 arrays.")
    if not (len(task_indices) == len(success_labels) == len(interventions)):
        raise ValueError("Stratification inputs must have equal lengths.")
    if num_samples <= 0:
        raise ValueError("'num_samples' must be positive.")
    if len(task_indices) == 0:
        return np.empty(0, dtype=np.int64)

    rng = np.random.default_rng(seed)
    strata: dict[tuple[int, str, int], list[int]] = defaultdict(list)
    for row_idx, (task_idx, success, intervention) in enumerate(
        zip(task_indices, success_labels, interventions, strict=True)
    ):
        key = (int(task_idx), str(success), int(float(intervention) > 0.5))
        strata[key].append(row_idx)

    shuffled: dict[tuple[int, str, int], list[int]] = {}
    for key in sorted(strata):
        shuffled[key] = rng.permutation(strata[key]).astype(np.int64).tolist()

    target = min(int(num_samples), len(task_indices))
    selected: list[int] = []
    keys = list(shuffled)
    while len(selected) < target:
        made_progress = False
        for key in keys:
            if shuffled[key] and len(selected) < target:
                selected.append(shuffled[key].pop())
                made_progress = True
        if not made_progress:
            break
    return np.asarray(selected, dtype=np.int64)


def summarize_action_chunks(
    *,
    chunks: np.ndarray,
    recorded_actions: np.ndarray,
    action_min: np.ndarray,
    action_max: np.ndarray,
    hand_index: int,
) -> dict[str, Any]:
    """Summarize numerical validity, bounds, smoothness, and first-action error."""
    chunks = np.asarray(chunks, dtype=np.float32)
    recorded_actions = np.asarray(recorded_actions, dtype=np.float32)
    action_min = np.asarray(action_min, dtype=np.float32).reshape(-1)
    action_max = np.asarray(action_max, dtype=np.float32).reshape(-1)
    if chunks.ndim != 3:
        raise ValueError(f"'chunks' must have shape [sample, step, action], got {chunks.shape}.")
    if recorded_actions.shape != (chunks.shape[0], chunks.shape[2]):
        raise ValueError("'recorded_actions' must have shape [sample, action].")
    if action_min.shape != (chunks.shape[2],) or action_max.shape != (chunks.shape[2],):
        raise ValueError("Action bounds must match the action dimension.")
    if not 0 <= hand_index < chunks.shape[2]:
        raise ValueError("'hand_index' is outside the action dimension.")

    finite = np.isfinite(chunks)
    range_violations = finite & ((chunks < action_min[None, None, :]) | (chunks > action_max[None, None, :]))
    range_violation_samples = np.any(range_violations, axis=(1, 2))
    hand = chunks[:, :, hand_index]
    hand_violations = np.isfinite(hand) & ((hand < 0.0) | (hand > 100.0))
    deltas = np.abs(np.diff(chunks, axis=1))
    first_error = np.abs(chunks[:, 0, :] - recorded_actions)

    def finite_stat(values: np.ndarray, reducer, default: float = float("nan")) -> float:
        values = values[np.isfinite(values)]
        return float(reducer(values)) if values.size else default

    return {
        "shape": list(chunks.shape),
        "all_finite": bool(np.all(finite)),
        "nonfinite_value_count": int(np.size(finite) - np.count_nonzero(finite)),
        "training_range_violation_count": int(np.count_nonzero(range_violations)),
        "training_range_violation_sample_count": int(np.count_nonzero(range_violation_samples)),
        "hand_hard_bound_violation_count": int(np.count_nonzero(hand_violations)),
        "max_abs_consecutive_delta": finite_stat(deltas, np.max, default=0.0),
        "p95_abs_consecutive_delta": finite_stat(deltas, lambda x: np.quantile(x, 0.95), default=0.0),
        "per_dimension_max_abs_consecutive_delta": [
            finite_stat(deltas[:, :, i], np.max, default=0.0) for i in range(chunks.shape[2])
        ],
        "first_action_mae": finite_stat(first_error, np.mean),
        "per_dimension_min": [finite_stat(chunks[:, :, i], np.min) for i in range(chunks.shape[2])],
        "per_dimension_max": [finite_stat(chunks[:, :, i], np.max) for i in range(chunks.shape[2])],
    }


def summarize_condition_differences(
    *,
    positive: np.ndarray,
    negative: np.ndarray,
    untagged: np.ndarray,
) -> dict[str, float]:
    positive = np.asarray(positive, dtype=np.float32)
    negative = np.asarray(negative, dtype=np.float32)
    untagged = np.asarray(untagged, dtype=np.float32)
    if positive.shape != negative.shape or positive.shape != untagged.shape:
        raise ValueError("Conditioned action chunks must have identical shapes.")
    if positive.ndim != 3:
        raise ValueError("Conditioned action chunks must have shape [sample, step, action].")

    positive_negative = np.linalg.norm(positive - negative, axis=-1)
    positive_untagged = np.linalg.norm(positive - untagged, axis=-1)
    return {
        "positive_vs_negative_mean_l2": float(np.mean(positive_negative)),
        "positive_vs_negative_max_l2": float(np.max(positive_negative)),
        "positive_vs_untagged_mean_l2": float(np.mean(positive_untagged)),
        "positive_vs_untagged_max_l2": float(np.max(positive_untagged)),
    }


def _load_frame_metadata(dataset_root: Path) -> dict[str, np.ndarray]:
    import pyarrow.parquet as pq

    data_files = sorted((dataset_root / "data").glob("chunk-*/file-*.parquet"))
    episode_files = sorted((dataset_root / "meta/episodes").glob("chunk-*/file-*.parquet"))
    if not data_files or not episode_files:
        raise FileNotFoundError("Dataset parquet files are missing.")

    frame_table = pq.read_table(
        data_files,
        columns=[
            "index",
            "episode_index",
            "frame_index",
            "task_index",
            "complementary_info.is_intervention",
        ],
    ).combine_chunks()
    episode_table = pq.read_table(episode_files, columns=["episode_index", "episode_success"]).combine_chunks()
    episode_success = dict(
        zip(
            episode_table["episode_index"].to_numpy().astype(np.int64),
            episode_table["episode_success"].to_pylist(),
            strict=True,
        )
    )
    episode_indices = frame_table["episode_index"].to_numpy().astype(np.int64)
    return {
        "index": frame_table["index"].to_numpy().astype(np.int64),
        "episode_index": episode_indices,
        "frame_index": frame_table["frame_index"].to_numpy().astype(np.int64),
        "task_index": frame_table["task_index"].to_numpy().astype(np.int64),
        "intervention": frame_table["complementary_info.is_intervention"].to_numpy().astype(np.float32),
        "success": np.asarray([episode_success[int(ep)] for ep in episode_indices]),
    }


def _load_saved_rename_map(policy_path: Path) -> dict[str, str]:
    config = json.loads((policy_path / "policy_preprocessor.json").read_text())
    for step in config.get("steps", []):
        if step.get("registry_name") == "rename_observations_processor":
            return dict(step.get("config", {}).get("rename_map", {}))
    return {}


def _to_json_list(values: np.ndarray) -> str:
    return json.dumps(np.asarray(values).astype(float).tolist(), separators=(",", ":"))


def run_offline_evaluation(args: argparse.Namespace) -> dict[str, Any]:
    import torch

    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.factory import make_policy, make_pre_post_processors
    from lerobot.rl.acp_tags import build_acp_tagged_task

    dataset_root = args.dataset_root.resolve()
    policy_path = args.policy_path.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=False)

    log_path = output_dir / "offline_inference.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.FileHandler(log_path), logging.StreamHandler()],
        force=True,
    )
    logging.info("Dataset root: %s", dataset_root)
    logging.info("Policy path: %s", policy_path)
    logging.info("Device: %s | requested samples: %d", args.device, args.num_samples)

    metadata = _load_frame_metadata(dataset_root)
    selected_rows = select_stratified_indices(
        task_indices=metadata["task_index"],
        success_labels=metadata["success"],
        interventions=metadata["intervention"],
        num_samples=args.num_samples,
        seed=args.seed,
    )
    selected_indices = metadata["index"][selected_rows]

    dataset = LeRobotDataset(
        args.dataset_repo_id,
        root=dataset_root,
        download_videos=False,
        video_backend=args.video_backend,
    )
    policy_cfg = PreTrainedConfig.from_pretrained(policy_path, local_files_only=True)
    policy_cfg.pretrained_path = policy_path
    policy_cfg.device = args.device
    policy_cfg.push_to_hub = False
    rename_map = _load_saved_rename_map(policy_path)
    policy = make_policy(policy_cfg, ds_meta=dataset.meta, rename_map=rename_map)
    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=policy_cfg,
        pretrained_path=str(policy_path),
        preprocessor_overrides={"device_processor": {"device": args.device}},
    )
    policy.eval()

    action_min = np.asarray(dataset.meta.stats["action"]["min"], dtype=np.float32).reshape(-1)
    action_max = np.asarray(dataset.meta.stats["action"]["max"], dtype=np.float32).reshape(-1)
    action_names = dataset.meta.features["action"].get("names") or [f"action_{i}" for i in range(len(action_min))]
    hand_index = action_names.index("hand_percent.pos")
    image_keys = sorted(dataset.meta.camera_keys)
    observation_keys = ["observation.state", *image_keys]
    conditions = ("positive", "negative", "untagged")
    chunks_by_condition: dict[str, list[np.ndarray]] = {condition: [] for condition in conditions}
    recorded_actions: list[np.ndarray] = []
    prediction_rows: list[dict[str, Any]] = []
    flagged_rows: list[dict[str, Any]] = []

    started_at = time.perf_counter()
    for sample_number, absolute_index in enumerate(selected_indices.tolist()):
        sample = dataset[int(absolute_index)]
        task = str(sample["task"])
        recorded_action = sample["action"].detach().cpu().numpy().astype(np.float32)
        recorded_actions.append(recorded_action)
        base_observation = {key: sample[key] for key in observation_keys}

        sample_chunks: dict[str, np.ndarray] = {}
        for condition in conditions:
            if condition == "positive":
                conditioned_task = build_acp_tagged_task(task, is_positive=True)
            elif condition == "negative":
                conditioned_task = build_acp_tagged_task(task, is_positive=False)
            else:
                conditioned_task = task

            raw_input = {**base_observation, "task": conditioned_task}
            condition_seed = args.seed + int(absolute_index)
            torch.manual_seed(condition_seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(condition_seed)
            policy.reset()
            processed = preprocessor(raw_input)
            with torch.inference_mode():
                action_chunk = policy.predict_action_chunk(processed)
                action_chunk = postprocessor(action_chunk)
            chunk_np = action_chunk.detach().cpu().numpy().astype(np.float32)
            if chunk_np.ndim == 3 and chunk_np.shape[0] == 1:
                chunk_np = chunk_np[0]
            if chunk_np.ndim != 2:
                raise ValueError(f"Unexpected action chunk shape {chunk_np.shape} for index {absolute_index}.")
            sample_chunks[condition] = chunk_np
            chunks_by_condition[condition].append(chunk_np)

            finite = np.isfinite(chunk_np)
            range_violations = finite & (
                (chunk_np < action_min[None, :]) | (chunk_np > action_max[None, :])
            )
            hand = chunk_np[:, hand_index]
            hand_violations = np.isfinite(hand) & ((hand < 0.0) | (hand > 100.0))
            max_delta = float(np.nanmax(np.abs(np.diff(chunk_np, axis=0)))) if chunk_np.shape[0] > 1 else 0.0
            prediction_rows.append(
                {
                    "sample_number": sample_number,
                    "index": int(absolute_index),
                    "episode_index": int(sample["episode_index"].item()),
                    "frame_index": int(sample["frame_index"].item()),
                    "task_index": int(sample["task_index"].item()),
                    "task": task,
                    "episode_success": str(metadata["success"][selected_rows[sample_number]]),
                    "is_intervention": int(float(sample["complementary_info.is_intervention"].item()) > 0.5),
                    "condition": condition,
                    "finite": bool(np.all(finite)),
                    "training_range_violation_count": int(np.count_nonzero(range_violations)),
                    "hand_hard_bound_violation_count": int(np.count_nonzero(hand_violations)),
                    "max_abs_consecutive_delta": max_delta,
                    "first_action": _to_json_list(chunk_np[0]),
                    "recorded_action": _to_json_list(recorded_action),
                    "chunk_min": _to_json_list(np.nanmin(chunk_np, axis=0)),
                    "chunk_max": _to_json_list(np.nanmax(chunk_np, axis=0)),
                }
            )

        positive_chunk = sample_chunks["positive"]
        positive_finite = np.isfinite(positive_chunk)
        positive_range = positive_finite & (
            (positive_chunk < action_min[None, :]) | (positive_chunk > action_max[None, :])
        )
        positive_hand = positive_chunk[:, hand_index]
        positive_hand_violation = np.isfinite(positive_hand) & (
            (positive_hand < 0.0) | (positive_hand > 100.0)
        )
        reasons = []
        if not bool(np.all(positive_finite)):
            reasons.append("nonfinite")
        if bool(np.any(positive_range)):
            reasons.append("outside_training_range")
        if bool(np.any(positive_hand_violation)):
            reasons.append("hand_outside_0_100")
        if reasons:
            flagged_rows.append(
                {
                    "index": int(absolute_index),
                    "episode_index": int(sample["episode_index"].item()),
                    "frame_index": int(sample["frame_index"].item()),
                    "task": task,
                    "reasons": ";".join(reasons),
                }
            )
        logging.info("Sample %d/%d complete | index=%d", sample_number + 1, len(selected_indices), absolute_index)

    stacked = {condition: np.stack(chunks) for condition, chunks in chunks_by_condition.items()}
    recorded_np = np.stack(recorded_actions)
    summaries = {
        condition: summarize_action_chunks(
            chunks=stacked[condition],
            recorded_actions=recorded_np,
            action_min=action_min,
            action_max=action_max,
            hand_index=hand_index,
        )
        for condition in conditions
    }
    condition_differences = summarize_condition_differences(
        positive=stacked["positive"],
        negative=stacked["negative"],
        untagged=stacked["untagged"],
    )
    positive_summary = summaries["positive"]
    hard_checks = {
        "shape_is_expected": positive_summary["shape"][1:] == [int(policy_cfg.chunk_size), len(action_min)],
        "all_values_finite": positive_summary["all_finite"],
        "hand_within_0_100": positive_summary["hand_hard_bound_violation_count"] == 0,
        "acp_prompt_changes_output": condition_differences["positive_vs_negative_mean_l2"] > 1e-6,
    }
    stratum_counts: dict[str, int] = defaultdict(int)
    for row in selected_rows:
        key = (
            f"task={int(metadata['task_index'][row])}|success={metadata['success'][row]}|"
            f"intervention={int(metadata['intervention'][row] > 0.5)}"
        )
        stratum_counts[key] += 1

    report = {
        "dataset_root": str(dataset_root),
        "policy_path": str(policy_path),
        "device": args.device,
        "seed": args.seed,
        "num_samples": len(selected_indices),
        "selected_indices": selected_indices.astype(int).tolist(),
        "selected_strata": dict(sorted(stratum_counts.items())),
        "action_names": list(action_names),
        "training_action_min": action_min.astype(float).tolist(),
        "training_action_max": action_max.astype(float).tolist(),
        "condition_summaries": summaries,
        "condition_differences": condition_differences,
        "hard_checks": hard_checks,
        "offline_pass": bool(all(hard_checks.values())),
        "elapsed_seconds": float(time.perf_counter() - started_at),
    }

    with (output_dir / "action_predictions.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(prediction_rows[0]))
        writer.writeheader()
        writer.writerows(prediction_rows)
    with (output_dir / "flagged_samples.csv").open("w", newline="") as f:
        fieldnames = ["index", "episode_index", "frame_index", "task", "reasons"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(flagged_rows)
    (output_dir / "summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    logging.info("Offline checks: %s", hard_checks)
    logging.info("Offline pass: %s", report["offline_pass"])
    logging.info("Wrote report to %s", output_dir)
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-repo-id", required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--policy-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--num-samples", type=int, default=32)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--video-backend", default="torchcodec")
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    run_offline_evaluation(args)


if __name__ == "__main__":
    main()
