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

"""Prepare one Evo-RL round from curated demonstrations and HIL rollouts.

The source datasets are never modified. The generated dataset keeps both
successful and failed rollout episodes, marks demonstration policy actions as
invalid placeholders, normalizes camera names/codecs, and records every clamp
applied to the executed hand action.
"""

import copy
import json
import logging
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from lerobot.configs import parser
from lerobot.datasets.aggregate import aggregate_datasets
from lerobot.datasets.compute_stats import get_feature_stats
from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
from lerobot.datasets.utils import write_info, write_stats
from lerobot.utils.recording_annotations import EPISODE_SUCCESS
from lerobot.utils.utils import init_logging


POLICY_ACTION = "complementary_info.policy_action"
POLICY_ACTION_VALID = "complementary_info.policy_action_valid"
IS_INTERVENTION = "complementary_info.is_intervention"
HIL_STATE = "complementary_info.state"
COLLECTOR_POLICY_ID = "complementary_info.collector_policy_id"

DEFAULT_CAMERA_MAP = {
    "observation.images.camera1": "observation.images.top",
    "observation.images.camera2": "observation.images.wrist",
}

ACTION_FIX_COLUMNS = [
    "episode_index",
    "frame_index",
    "dataset_index",
    "old_action",
    "new_action",
    "reason",
]


@dataclass
class PrepareEvoRLRoundConfig:
    demo_repo_id: str
    demo_root: str
    hil_repo_id: str
    hil_root: str
    output_repo_id: str
    output_root: str
    work_root: str | None = None
    demo_collector_policy_id: str = "human_demo"
    hand_action_name: str = "hand_percent.pos"
    hand_action_min: float = 0.0
    hand_action_max: float = 100.0
    target_video_codec: str = "h264"
    ffmpeg_preset: str = "medium"
    ffmpeg_crf: int = 18
    value_training_steps: int = 8_000
    # Keep normalized source videos as separate output shards. Setting the
    # threshold below any real MP4 size prevents PyAV packet concatenation,
    # which is unsafe for some H.264 streams with reordered frames.
    video_files_size_in_mb: float = 0.001


def normalize_demo_frames(
    frames: pd.DataFrame,
    action_dim: int,
    collector_policy_id: str = "human_demo",
) -> pd.DataFrame:
    """Add merge-compatible HIL columns without inventing demo policy output."""
    normalized = frames.copy()
    normalized[POLICY_ACTION] = [np.zeros(action_dim, dtype=np.float32) for _ in range(len(frames))]
    normalized[POLICY_ACTION_VALID] = np.zeros(len(frames), dtype=np.float32)
    normalized[IS_INTERVENTION] = np.zeros(len(frames), dtype=np.float32)
    normalized[HIL_STATE] = np.zeros(len(frames), dtype=np.float32)
    normalized[COLLECTOR_POLICY_ID] = [collector_policy_id] * len(frames)
    return normalized


def normalize_hil_frames(
    frames: pd.DataFrame,
    hand_action_index: int,
    hand_action_min: float = 0.0,
    hand_action_max: float = 100.0,
    hand_action_name: str = "hand_percent.pos",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Clamp executed hand actions while preserving raw policy actions."""
    normalized = frames.copy()
    intervention = normalized[IS_INTERVENTION].astype(float).to_numpy() >= 0.5
    collector = normalized[COLLECTOR_POLICY_ID].astype(str).str.lower()
    human_collector = collector.str.startswith("human").to_numpy()
    normalized[POLICY_ACTION_VALID] = (~intervention & ~human_collector).astype(np.float32)

    audit_rows = []
    fixed_actions = []
    for row in normalized.itertuples(index=False):
        action = np.asarray(getattr(row, "action"), dtype=np.float32).copy()
        old_value = float(action[hand_action_index])
        new_value = float(np.clip(old_value, hand_action_min, hand_action_max))
        action[hand_action_index] = new_value
        fixed_actions.append(action)
        if old_value == new_value:
            continue

        direction = "below" if old_value < hand_action_min else "above"
        boundary = hand_action_min if old_value < hand_action_min else hand_action_max
        audit_rows.append(
            {
                "episode_index": int(getattr(row, "episode_index")),
                "frame_index": int(getattr(row, "frame_index")),
                "dataset_index": int(getattr(row, "index")),
                "old_action": old_value,
                "new_action": new_value,
                "reason": (
                    f"{hand_action_name} {direction} {boundary:.1f}; clamped executed action"
                ),
            }
        )

    normalized["action"] = fixed_actions
    return normalized, pd.DataFrame(audit_rows, columns=ACTION_FIX_COLUMNS)


def rename_camera_metadata_features(
    features: dict,
    camera_map: dict[str, str],
    video_codec: str,
) -> dict:
    """Rename video feature keys and declare the codec used after re-encoding."""
    renamed = {}
    for old_key, feature in features.items():
        new_key = camera_map.get(old_key, old_key)
        new_feature = copy.deepcopy(feature)
        if old_key in camera_map and new_feature.get("dtype") == "video":
            new_feature.setdefault("info", {})["video.codec"] = video_codec
        renamed[new_key] = new_feature
    return renamed


def rename_camera_metadata_columns(
    metadata: pd.DataFrame,
    camera_map: dict[str, str],
) -> pd.DataFrame:
    """Rename camera paths embedded in episode metadata and statistics columns."""
    renamed_columns = {}
    for column in metadata.columns:
        new_column = column
        for old_key, new_key in camera_map.items():
            new_column = new_column.replace(old_key, new_key)
        renamed_columns[column] = new_column
    return metadata.rename(columns=renamed_columns)


def _feature_definitions(action_feature: dict) -> dict[str, dict]:
    action_names = copy.deepcopy(action_feature.get("names"))
    return {
        POLICY_ACTION: {
            "dtype": "float32",
            "shape": list(action_feature["shape"]),
            "names": action_names,
        },
        IS_INTERVENTION: {"dtype": "float32", "shape": [1], "names": ["is_intervention"]},
        HIL_STATE: {"dtype": "float32", "shape": [1], "names": ["state"]},
        COLLECTOR_POLICY_ID: {
            "dtype": "string",
            "shape": [1],
            "names": ["collector_policy_id"],
        },
        POLICY_ACTION_VALID: {
            "dtype": "float32",
            "shape": [1],
            "names": ["policy_action_valid"],
        },
    }


def _constant_stats(value: float, count: int, width: int = 1) -> dict[str, np.ndarray]:
    values = np.full((count, width), value, dtype=np.float32)
    return _normalize_stat_array_dtypes(get_feature_stats(values, axis=0, keepdims=False))


def _normalize_stat_array_dtypes(stats: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Use one Arrow-compatible dtype for every value in a statistic column."""
    return {
        stat_name: np.asarray(value, dtype=np.int64 if stat_name == "count" else np.float64)
        for stat_name, value in stats.items()
    }


def _write_transformed_parquet(path: Path, dataframe: pd.DataFrame) -> None:
    temp_path = path.with_suffix(".tmp.parquet")
    dataframe.to_parquet(temp_path, index=False)
    os.replace(temp_path, path)


def _set_episode_feature_stats(
    episodes: pd.DataFrame,
    feature_name: str,
    stats_by_episode: dict[int, dict[str, np.ndarray]],
) -> pd.DataFrame:
    updated = episodes.copy()
    for stat_name in ["min", "max", "mean", "std", "count", "q01", "q10", "q50", "q90", "q99"]:
        column = f"stats/{feature_name}/{stat_name}"
        updated[column] = [stats_by_episode[int(ep_idx)][stat_name] for ep_idx in updated["episode_index"]]
    return updated


def _numeric_stats_by_episode(
    values_by_episode: dict[int, list[np.ndarray]],
) -> dict[int, dict[str, np.ndarray]]:
    return {
        episode_index: _normalize_stat_array_dtypes(
            get_feature_stats(np.stack(values), axis=0, keepdims=False)
        )
        for episode_index, values in values_by_episode.items()
    }


def _copy_source_dataset(source_root: Path, destination_root: Path) -> None:
    if destination_root.exists():
        raise FileExistsError(
            f"Derived dataset path already exists: {destination_root}. "
            "Choose a new work_root/output_root; source data is never overwritten."
        )
    shutil.copytree(source_root, destination_root)


def _prepare_demo_dataset(
    source_root: Path,
    destination_root: Path,
    collector_policy_id: str,
) -> None:
    _copy_source_dataset(source_root, destination_root)
    info_path = destination_root / "meta/info.json"
    info = json.loads(info_path.read_text())
    action_feature = info["features"]["action"]
    action_dim = int(action_feature["shape"][0])
    info["features"].update(_feature_definitions(action_feature))
    write_info(info, destination_root)

    for parquet_path in sorted((destination_root / "data").glob("*/*.parquet")):
        frames = pd.read_parquet(parquet_path)
        frames = normalize_demo_frames(frames, action_dim, collector_policy_id)
        _write_transformed_parquet(parquet_path, frames)

    for parquet_path in sorted((destination_root / "meta/episodes").glob("*/*.parquet")):
        episodes = pd.read_parquet(parquet_path)
        episodes["episode_success"] = EPISODE_SUCCESS
        for feature_name, width in [
            (POLICY_ACTION, action_dim),
            (POLICY_ACTION_VALID, 1),
            (IS_INTERVENTION, 1),
            (HIL_STATE, 1),
        ]:
            per_episode_stats = {
                int(row.episode_index): _constant_stats(0.0, int(row.length), width)
                for row in episodes.itertuples(index=False)
            }
            episodes = _set_episode_feature_stats(episodes, feature_name, per_episode_stats)
        _write_transformed_parquet(parquet_path, episodes)

    meta = LeRobotDatasetMetadata("derived/demo_normalized", root=destination_root)
    stats = dict(meta.stats)
    stats[POLICY_ACTION] = _constant_stats(0.0, meta.total_frames, action_dim)
    stats[POLICY_ACTION_VALID] = _constant_stats(0.0, meta.total_frames)
    stats[IS_INTERVENTION] = _constant_stats(0.0, meta.total_frames)
    stats[HIL_STATE] = _constant_stats(0.0, meta.total_frames)
    write_stats(stats, destination_root)


def _probe_video(path: Path) -> dict:
    command = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=codec_name,nb_frames:format=duration",
        "-of",
        "json",
        str(path),
    ]
    return json.loads(subprocess.run(command, check=True, capture_output=True, text=True).stdout)


def _reencode_video_h264(path: Path, preset: str, crf: int) -> None:
    source_probe = _probe_video(path)
    temp_path = path.with_name(f"{path.stem}.h264-tmp.mp4")
    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(path),
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        preset,
        "-crf",
        str(crf),
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(temp_path),
    ]
    subprocess.run(command, check=True)
    destination_probe = _probe_video(temp_path)
    destination_stream = destination_probe["streams"][0]
    if destination_stream["codec_name"] != "h264":
        raise RuntimeError(f"Expected H.264 output for {path}, got {destination_stream['codec_name']}")
    source_frames = source_probe["streams"][0].get("nb_frames")
    destination_frames = destination_stream.get("nb_frames")
    if source_frames not in {None, "N/A"} and destination_frames != source_frames:
        raise RuntimeError(
            f"Frame count changed while re-encoding {path}: {source_frames} -> {destination_frames}"
        )
    os.replace(temp_path, path)


def _rename_video_directories(root: Path, camera_map: dict[str, str]) -> None:
    videos_root = root / "videos"
    for old_key, new_key in camera_map.items():
        source = videos_root / old_key
        destination = videos_root / new_key
        if not source.exists():
            raise FileNotFoundError(f"Missing source video directory: {source}")
        if destination.exists():
            raise FileExistsError(f"Refusing to replace existing video directory: {destination}")
        source.rename(destination)


def _prepare_hil_dataset(
    source_root: Path,
    destination_root: Path,
    camera_map: dict[str, str],
    hand_action_name: str,
    hand_action_min: float,
    hand_action_max: float,
    target_video_codec: str,
    ffmpeg_preset: str,
    ffmpeg_crf: int,
) -> pd.DataFrame:
    _copy_source_dataset(source_root, destination_root)
    info_path = destination_root / "meta/info.json"
    info = json.loads(info_path.read_text())
    action_feature = info["features"]["action"]
    action_names = list(action_feature.get("names") or [])
    if hand_action_name not in action_names:
        raise ValueError(f"Action feature does not contain '{hand_action_name}': {action_names}")
    hand_action_index = action_names.index(hand_action_name)
    info["features"] = rename_camera_metadata_features(
        info["features"], camera_map, video_codec=target_video_codec
    )
    info["features"].update(
        {POLICY_ACTION_VALID: _feature_definitions(action_feature)[POLICY_ACTION_VALID]}
    )
    write_info(info, destination_root)

    audit_parts = []
    action_values_by_episode: dict[int, list[np.ndarray]] = {}
    valid_values_by_episode: dict[int, list[np.ndarray]] = {}
    for parquet_path in sorted((destination_root / "data").glob("*/*.parquet")):
        frames = pd.read_parquet(parquet_path)
        frames, audit = normalize_hil_frames(
            frames,
            hand_action_index=hand_action_index,
            hand_action_min=hand_action_min,
            hand_action_max=hand_action_max,
            hand_action_name=hand_action_name,
        )
        if not audit.empty:
            audit_parts.append(audit)
        for episode_index, action, valid in zip(
            frames["episode_index"],
            frames["action"],
            frames[POLICY_ACTION_VALID],
            strict=True,
        ):
            episode_index = int(episode_index)
            action_values_by_episode.setdefault(episode_index, []).append(
                np.asarray(action, dtype=np.float32)
            )
            valid_values_by_episode.setdefault(episode_index, []).append(
                np.asarray([valid], dtype=np.float32)
            )
        _write_transformed_parquet(parquet_path, frames)

    action_stats_by_episode = _numeric_stats_by_episode(action_values_by_episode)
    valid_stats_by_episode = _numeric_stats_by_episode(valid_values_by_episode)
    for parquet_path in sorted((destination_root / "meta/episodes").glob("*/*.parquet")):
        episodes = pd.read_parquet(parquet_path)
        episodes = rename_camera_metadata_columns(episodes, camera_map)
        episodes = _set_episode_feature_stats(episodes, "action", action_stats_by_episode)
        episodes = _set_episode_feature_stats(episodes, POLICY_ACTION_VALID, valid_stats_by_episode)
        _write_transformed_parquet(parquet_path, episodes)

    _rename_video_directories(destination_root, camera_map)
    for video_path in sorted((destination_root / "videos").glob("*/*/*.mp4")):
        _reencode_video_h264(video_path, preset=ffmpeg_preset, crf=ffmpeg_crf)

    meta = LeRobotDatasetMetadata("derived/hil_normalized", root=destination_root)
    stats = {
        camera_map.get(key, key): value
        for key, value in meta.stats.items()
    }
    all_actions = np.concatenate(
        [np.stack(action_values_by_episode[index]) for index in sorted(action_values_by_episode)], axis=0
    )
    all_valid = np.concatenate(
        [np.stack(valid_values_by_episode[index]) for index in sorted(valid_values_by_episode)], axis=0
    )
    stats["action"] = get_feature_stats(all_actions, axis=0, keepdims=False)
    stats[POLICY_ACTION_VALID] = get_feature_stats(all_valid, axis=0, keepdims=False)
    write_stats(stats, destination_root)

    if not audit_parts:
        return pd.DataFrame(columns=ACTION_FIX_COLUMNS)
    return pd.concat(audit_parts, ignore_index=True)[ACTION_FIX_COLUMNS]


def _episode_outcome_counts(meta: LeRobotDatasetMetadata) -> dict[str, int]:
    labels = list(meta.episodes["episode_success"])
    return {label: labels.count(label) for label in sorted(set(labels))}


@parser.wrap()
def prepare_evorl_round(cfg: PrepareEvoRLRoundConfig) -> LeRobotDataset:
    """Create and verify a merged, success/failure-aware Evo-RL round dataset."""
    init_logging()
    demo_root = Path(cfg.demo_root).expanduser().resolve()
    hil_root = Path(cfg.hil_root).expanduser().resolve()
    output_root = Path(cfg.output_root).expanduser().resolve()
    work_root = (
        Path(cfg.work_root).expanduser().resolve()
        if cfg.work_root is not None
        else output_root.parent / f".{output_root.name}_sources"
    )
    if output_root.exists():
        raise FileExistsError(f"Output dataset already exists: {output_root}")
    if work_root.exists():
        raise FileExistsError(f"Round preparation work directory already exists: {work_root}")
    if not demo_root.is_dir() or not hil_root.is_dir():
        raise FileNotFoundError(f"Source roots must exist: demo={demo_root}, hil={hil_root}")

    work_root.mkdir(parents=True)
    demo_normalized = work_root / "demo_normalized"
    hil_normalized = work_root / "hil_normalized"

    logging.info("Normalizing curated demonstrations from %s", demo_root)
    _prepare_demo_dataset(demo_root, demo_normalized, cfg.demo_collector_policy_id)
    logging.info("Normalizing HIL rollouts from %s", hil_root)
    action_fix_report = _prepare_hil_dataset(
        hil_root,
        hil_normalized,
        camera_map=DEFAULT_CAMERA_MAP,
        hand_action_name=cfg.hand_action_name,
        hand_action_min=cfg.hand_action_min,
        hand_action_max=cfg.hand_action_max,
        target_video_codec=cfg.target_video_codec,
        ffmpeg_preset=cfg.ffmpeg_preset,
        ffmpeg_crf=cfg.ffmpeg_crf,
    )

    demo_meta = LeRobotDatasetMetadata(cfg.demo_repo_id, root=demo_normalized)
    hil_meta = LeRobotDatasetMetadata(cfg.hil_repo_id, root=hil_normalized)
    logging.info("Aggregating %d demo + %d HIL episodes", demo_meta.total_episodes, hil_meta.total_episodes)
    aggregate_datasets(
        repo_ids=[cfg.demo_repo_id, cfg.hil_repo_id],
        aggr_repo_id=cfg.output_repo_id,
        roots=[demo_normalized, hil_normalized],
        aggr_root=output_root,
        video_files_size_in_mb=cfg.video_files_size_in_mb,
    )

    action_fix_report.to_csv(output_root / "action_fix_report.csv", index=False)
    merged_meta = LeRobotDatasetMetadata(cfg.output_repo_id, root=output_root)
    expected_episodes = demo_meta.total_episodes + hil_meta.total_episodes
    expected_frames = demo_meta.total_frames + hil_meta.total_frames
    if merged_meta.total_episodes != expected_episodes or merged_meta.total_frames != expected_frames:
        raise RuntimeError(
            "Merged dataset count mismatch: "
            f"episodes {merged_meta.total_episodes}/{expected_episodes}, "
            f"frames {merged_meta.total_frames}/{expected_frames}"
        )

    manifest = {
        "output_repo_id": cfg.output_repo_id,
        "sources": {
            "demo": {"repo_id": cfg.demo_repo_id, "root": str(demo_root)},
            "hil": {"repo_id": cfg.hil_repo_id, "root": str(hil_root)},
        },
        "source_data_mutated": False,
        "total_episodes": merged_meta.total_episodes,
        "total_frames": merged_meta.total_frames,
        "episode_success": _episode_outcome_counts(merged_meta),
        "action_fixes": len(action_fix_report),
        "demo_policy_action_semantics": {
            "value": "zero schema placeholder",
            "validity_feature": POLICY_ACTION_VALID,
            "validity_value": 0,
        },
        "hil_policy_action_semantics": "raw policy output preserved",
        "executed_action_hand_range": [cfg.hand_action_min, cfg.hand_action_max],
        "camera_map": DEFAULT_CAMERA_MAP,
        "video_codec": cfg.target_video_codec,
        "video_aggregation": {
            "packet_concatenation": False,
            "max_file_size_mb": cfg.video_files_size_in_mb,
        },
        "value_training_steps": {
            "round_1_experimental_setting": cfg.value_training_steps,
            "official_fixed_requirement": False,
        },
        "value_inference": {"n_step": 50, "positive_ratio": 0.3},
        "policy_training": {"steps": 30000, "indicator_dropout_prob": 0.3},
    }
    (output_root / "evorl_round_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
    )
    logging.info("Prepared Evo-RL round dataset at %s", output_root)
    return LeRobotDataset(cfg.output_repo_id, root=output_root)


def main():
    prepare_evorl_round()


if __name__ == "__main__":
    main()
