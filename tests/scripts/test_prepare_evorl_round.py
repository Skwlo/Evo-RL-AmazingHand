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

import numpy as np
import pandas as pd
import pytest

from lerobot.scripts.lerobot_prepare_evorl_round import (
    PrepareEvoRLRoundConfig,
    _numeric_stats_by_episode,
    _set_episode_feature_stats,
    _write_transformed_parquet,
    normalize_demo_frames,
    normalize_hil_frames,
    prepare_evorl_round,
    rename_camera_metadata_columns,
    rename_camera_metadata_features,
)


def test_prepare_evorl_round_accepts_programmatic_config(tmp_path):
    cfg = PrepareEvoRLRoundConfig(
        demo_repo_id="dummy/demo",
        demo_root=str(tmp_path / "missing_demo"),
        hil_repo_id="dummy/hil",
        hil_root=str(tmp_path / "missing_hil"),
        output_repo_id="dummy/output",
        output_root=str(tmp_path / "output"),
    )

    with pytest.raises(FileNotFoundError, match="Source roots must exist"):
        prepare_evorl_round(cfg)


def test_episode_stats_with_constant_and_varying_values_share_a_parquet_dtype(tmp_path):
    values_by_episode = {
        0: [np.array([0.0], dtype=np.float32)] * 3,
        1: [
            np.array([0.0], dtype=np.float32),
            np.array([1.0], dtype=np.float32),
            np.array([0.0], dtype=np.float32),
        ],
    }
    episodes = pd.DataFrame({"episode_index": [0, 1]})
    stats = _numeric_stats_by_episode(values_by_episode)
    episodes = _set_episode_feature_stats(
        episodes, "complementary_info.policy_action_valid", stats
    )
    output = tmp_path / "episodes.parquet"

    _write_transformed_parquet(output, episodes)

    reloaded = pd.read_parquet(output)
    assert reloaded["stats/complementary_info.policy_action_valid/q01"].map(lambda x: x.dtype).tolist() == [
        np.dtype("float64"),
        np.dtype("float64"),
    ]


def test_normalize_demo_frames_marks_policy_action_placeholder_invalid():
    frames = pd.DataFrame(
        {
            "action": [
                np.array([1.0, 2.0, 3.0], dtype=np.float32),
                np.array([4.0, 5.0, 6.0], dtype=np.float32),
            ],
            "episode_index": [0, 0],
            "frame_index": [0, 1],
        }
    )

    normalized = normalize_demo_frames(frames, action_dim=3)

    np.testing.assert_array_equal(normalized.loc[0, "action"], np.array([1.0, 2.0, 3.0]))
    np.testing.assert_array_equal(normalized.loc[0, "complementary_info.policy_action"], np.zeros(3))
    assert normalized["complementary_info.policy_action_valid"].tolist() == [0.0, 0.0]
    assert normalized["complementary_info.is_intervention"].tolist() == [0.0, 0.0]
    assert normalized["complementary_info.state"].tolist() == [0.0, 0.0]
    assert normalized["complementary_info.collector_policy_id"].tolist() == ["human_demo", "human_demo"]


def test_normalize_hil_frames_clamps_executed_hand_action_and_audits_only_changed_frames():
    frames = pd.DataFrame(
        {
            "action": [
                np.array([1.0, 2.0, -3.0], dtype=np.float32),
                np.array([4.0, 5.0, 50.0], dtype=np.float32),
                np.array([7.0, 8.0, 103.0], dtype=np.float32),
            ],
            "complementary_info.policy_action": [
                np.array([1.0, 2.0, -3.0], dtype=np.float32),
                np.array([4.0, 5.0, 50.0], dtype=np.float32),
                np.array([7.0, 8.0, 103.0], dtype=np.float32),
            ],
            "complementary_info.is_intervention": [0.0, 1.0, 0.0],
            "complementary_info.collector_policy_id": ["pretrained", "human", "pretrained"],
            "episode_index": [3, 3, 4],
            "frame_index": [9, 10, 0],
            "index": [100, 101, 102],
        }
    )

    normalized, report = normalize_hil_frames(frames, hand_action_index=2)

    assert [float(action[2]) for action in normalized["action"]] == [0.0, 50.0, 100.0]
    assert [float(action[2]) for action in normalized["complementary_info.policy_action"]] == [
        -3.0,
        50.0,
        103.0,
    ]
    assert normalized["complementary_info.policy_action_valid"].tolist() == [1.0, 0.0, 1.0]
    assert report.to_dict(orient="records") == [
        {
            "episode_index": 3,
            "frame_index": 9,
            "dataset_index": 100,
            "old_action": -3.0,
            "new_action": 0.0,
            "reason": "hand_percent.pos below 0.0; clamped executed action",
        },
        {
            "episode_index": 4,
            "frame_index": 0,
            "dataset_index": 102,
            "old_action": 103.0,
            "new_action": 100.0,
            "reason": "hand_percent.pos above 100.0; clamped executed action",
        },
    ]


def test_camera_rename_updates_feature_video_codec_and_episode_stat_columns():
    camera_map = {
        "observation.images.camera1": "observation.images.top",
        "observation.images.camera2": "observation.images.wrist",
    }
    features = {
        "action": {"dtype": "float32", "shape": [3], "names": None},
        "observation.images.camera1": {
            "dtype": "video",
            "shape": [8, 8, 3],
            "names": ["height", "width", "channels"],
            "info": {"video.codec": "av1", "video.pix_fmt": "yuv420p"},
        },
        "observation.images.camera2": {
            "dtype": "video",
            "shape": [8, 8, 3],
            "names": ["height", "width", "channels"],
            "info": {"video.codec": "av1", "video.pix_fmt": "yuv420p"},
        },
    }
    episodes = pd.DataFrame(
        {
            "videos/observation.images.camera1/file_index": [0],
            "stats/observation.images.camera1/mean": [np.array([0.2, 0.3, 0.4])],
            "videos/observation.images.camera2/file_index": [1],
            "unrelated": ["keep"],
        }
    )

    renamed_features = rename_camera_metadata_features(features, camera_map, video_codec="h264")
    renamed_episodes = rename_camera_metadata_columns(episodes, camera_map)

    assert "observation.images.camera1" not in renamed_features
    assert renamed_features["observation.images.top"]["info"]["video.codec"] == "h264"
    assert renamed_features["observation.images.wrist"]["info"]["video.codec"] == "h264"
    assert renamed_episodes.columns.tolist() == [
        "videos/observation.images.top/file_index",
        "stats/observation.images.top/mean",
        "videos/observation.images.wrist/file_index",
        "unrelated",
    ]
    assert renamed_episodes.loc[0, "unrelated"] == "keep"
