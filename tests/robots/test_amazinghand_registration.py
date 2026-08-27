from lerobot.robots.config import RobotConfig
from lerobot.robots.utils import make_robot_from_config
from lerobot.teleoperators.config import TeleoperatorConfig
from lerobot.teleoperators.utils import make_teleoperator_from_config


def test_amazinghand_robot_config_is_registered_without_connecting():
    from lerobot.robots.amazinghand import AmazingHandRobotConfig

    cfg = AmazingHandRobotConfig(port="/dev/test-arm")
    assert cfg.type == "amazinghand"
    assert RobotConfig.get_choice_class("amazinghand") is AmazingHandRobotConfig


def test_amazinghand_teleop_config_is_registered_without_connecting():
    from lerobot.teleoperators.amazinghand import AmazingHandTeleopConfig

    cfg = AmazingHandTeleopConfig(port="/dev/test-leader")
    assert cfg.type == "amazinghand_teleop"
    assert TeleoperatorConfig.get_choice_class("amazinghand_teleop") is AmazingHandTeleopConfig


def test_robot_factory_is_lazy_for_amazinghand(monkeypatch):
    import lerobot.robots.amazinghand as amazinghand

    class StubRobot:
        def __init__(self, config):
            self.config = config

    monkeypatch.setattr(amazinghand, "AmazingHandRobot", StubRobot)
    from lerobot.robots.amazinghand import AmazingHandRobotConfig

    robot = make_robot_from_config(AmazingHandRobotConfig(port="/dev/test-arm"))
    assert isinstance(robot, StubRobot)


def test_teleoperator_factory_is_lazy_for_amazinghand(monkeypatch):
    import lerobot.teleoperators.amazinghand as amazinghand

    class StubTeleop:
        def __init__(self, config):
            self.config = config

    monkeypatch.setattr(amazinghand, "AmazingHandTeleop", StubTeleop)
    from lerobot.teleoperators.amazinghand import AmazingHandTeleopConfig

    teleop = make_teleoperator_from_config(AmazingHandTeleopConfig(port="/dev/test-leader"))
    assert isinstance(teleop, StubTeleop)
