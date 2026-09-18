import numpy as np

from lerobot.scripts.lerobot_offline_acp_eval import (
    select_stratified_indices,
    summarize_action_chunks,
    summarize_condition_differences,
)


def test_select_stratified_indices_covers_each_available_stratum():
    task_indices = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int64)
    success_labels = np.array(
        ["success", "success", "failure", "failure", "success", "success", "failure", "failure"]
    )
    interventions = np.array([0, 0, 1, 1, 0, 0, 1, 1], dtype=np.int64)

    selected = select_stratified_indices(
        task_indices=task_indices,
        success_labels=success_labels,
        interventions=interventions,
        num_samples=4,
        seed=7,
    )

    assert len(selected) == 4
    assert len(set(selected.tolist())) == 4
    selected_strata = {
        (int(task_indices[i]), str(success_labels[i]), int(interventions[i])) for i in selected
    }
    assert selected_strata == {
        (0, "success", 0),
        (0, "failure", 1),
        (1, "success", 0),
        (1, "failure", 1),
    }
    assert np.array_equal(
        selected,
        select_stratified_indices(
            task_indices=task_indices,
            success_labels=success_labels,
            interventions=interventions,
            num_samples=4,
            seed=7,
        ),
    )


def test_summarize_action_chunks_reports_bounds_smoothness_and_mae():
    chunks = np.array(
        [
            [[0.0, 10.0], [1.0, 20.0], [3.0, 120.0]],
            [[-2.0, 50.0], [-1.0, 60.0], [0.0, 70.0]],
        ],
        dtype=np.float32,
    )
    recorded_actions = np.array([[0.0, 10.0], [-1.0, 50.0]], dtype=np.float32)

    summary = summarize_action_chunks(
        chunks=chunks,
        recorded_actions=recorded_actions,
        action_min=np.array([-1.0, 0.0], dtype=np.float32),
        action_max=np.array([2.0, 100.0], dtype=np.float32),
        hand_index=1,
    )

    assert summary["shape"] == [2, 3, 2]
    assert summary["all_finite"] is True
    assert summary["nonfinite_value_count"] == 0
    assert summary["training_range_violation_count"] == 3
    assert summary["training_range_violation_sample_count"] == 2
    assert summary["hand_hard_bound_violation_count"] == 1
    assert summary["max_abs_consecutive_delta"] == 100.0
    assert summary["per_dimension_max_abs_consecutive_delta"] == [2.0, 100.0]
    assert summary["first_action_mae"] == 0.25


def test_summarize_action_chunks_detects_nonfinite_values():
    chunks = np.array([[[0.0, np.nan], [1.0, 2.0]]], dtype=np.float32)

    summary = summarize_action_chunks(
        chunks=chunks,
        recorded_actions=np.array([[0.0, 0.0]], dtype=np.float32),
        action_min=np.array([-1.0, 0.0], dtype=np.float32),
        action_max=np.array([1.0, 100.0], dtype=np.float32),
        hand_index=1,
    )

    assert summary["all_finite"] is False
    assert summary["nonfinite_value_count"] == 1


def test_summarize_condition_differences_measures_prompt_effect():
    positive = np.zeros((2, 3, 2), dtype=np.float32)
    negative = np.ones((2, 3, 2), dtype=np.float32)
    untagged = np.zeros((2, 3, 2), dtype=np.float32)

    summary = summarize_condition_differences(
        positive=positive,
        negative=negative,
        untagged=untagged,
    )

    assert np.isclose(summary["positive_vs_negative_mean_l2"], np.sqrt(2.0))
    assert summary["positive_vs_untagged_mean_l2"] == 0.0
