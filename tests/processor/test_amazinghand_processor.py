from lerobot.processor.amazinghand_processor import AmazingHandTeleopToRobotActionProcessorStep
from lerobot.processor.factory import make_default_processors
from lerobot.teleoperators.so_leader.so_leader import SOLeader
from lerobot.scripts.recording_hil import get_robot_action_for_alignment


def test_maps_arm_and_gripper_actions():
    step = AmazingHandTeleopToRobotActionProcessorStep()
    result = step.action(
        {
            "shoulder_pan.pos": 1.0,
            "shoulder_lift.pos": 2.0,
            "elbow_flex.pos": 3.0,
            "wrist_flex.pos": 4.0,
            "wrist_roll.pos": 5.0,
            "gripper.pos": 25.0,
        }
    )
    assert result == {
        "joint_1.pos": 1.0,
        "joint_2.pos": 2.0,
        "joint_3.pos": 3.0,
        "joint_4.pos": 4.0,
        "joint_5.pos": 5.0,
        "hand_percent.pos": 25.0,
    }


def test_clamps_gripper_to_amazinghand_percent_range():
    step = AmazingHandTeleopToRobotActionProcessorStep()
    assert step.action({"gripper.pos": 200.0})["hand_percent.pos"] == 100.0


def test_default_processors_select_amazinghand_mapping_for_hil():
    teleop_pipeline, _, _ = make_default_processors(
        robot_type="amazinghand", teleop_type="amazinghand_teleop"
    )
    assert any(isinstance(step, AmazingHandTeleopToRobotActionProcessorStep) for step in teleop_pipeline.steps)


def test_default_processors_select_mapping_for_so101_leader_with_amazinghand():
    teleop_pipeline, _, _ = make_default_processors(
        robot_type="amazinghand", teleop_type="so101_leader"
    )
    assert any(isinstance(step, AmazingHandTeleopToRobotActionProcessorStep) for step in teleop_pipeline.steps)


def test_maps_amazinghand_pose_to_so101_leader_pose():
    result = SOLeader.robot_action_to_leader_action(
        {
            "joint_1.pos": 1.0,
            "joint_2.pos": 2.0,
            "joint_3.pos": 3.0,
            "joint_4.pos": 4.0,
            "joint_5.pos": 5.0,
            "hand_percent.pos": 40.0,
        }
    )
    assert result == {
        "shoulder_pan.pos": 1.0,
        "shoulder_lift.pos": 2.0,
        "elbow_flex.pos": 3.0,
        "wrist_flex.pos": 4.0,
        "wrist_roll.pos": 5.0,
        "gripper.pos": 40.0,
    }


def test_alignment_uses_only_follower_action_features():
    class Robot:
        action_features = ["joint_1.pos", "joint_2.pos", "hand_percent.pos"]

    observation = {
        "joint_1.pos": 11.0,
        "joint_2.pos": 22.0,
        "hand_percent.pos": 33.0,
        "extra.pos": 99.0,
    }
    assert get_robot_action_for_alignment(observation, Robot()) == {
        "joint_1.pos": 11.0,
        "joint_2.pos": 22.0,
        "hand_percent.pos": 33.0,
    }
