from lerobot.processor.amazinghand_processor import AmazingHandTeleopToRobotActionProcessorStep
from lerobot.processor.factory import make_default_processors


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
