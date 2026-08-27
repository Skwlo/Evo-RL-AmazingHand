from dataclasses import dataclass, field

from lerobot.cameras import CameraConfig

from ..config import RobotConfig
DEFAULT_HAND_MIDDLE_POSITIONS = [10.0, -10.0, -10.0, 0.0, 10.0, -10.0, 0.0, -5.0]
DEFAULT_HAND_OPEN_OFFSETS = [-35.0, 35.0, -35.0, 35.0, -35.0, 35.0, -35.0, 35.0]
DEFAULT_HAND_CLOSE_OFFSETS = [90.0, -90.0, 90.0, -90.0, 90.0, -90.0, 90.0, -90.0]


@RobotConfig.register_subclass("amazinghand")
@dataclass
class AmazingHandRobotConfig(RobotConfig):
    port: str
    port_hand: str = "/dev/r_hand"
    disable_torque_on_disconnect: bool = False
    max_relative_target: float | dict[str, float] | None = None
    cameras: dict[str, CameraConfig] = field(default_factory=dict)
    use_degrees: bool = True
    hand_speed: int = 6
    hand_poll_interval_s: float = 0.05
    hand_middle_positions: list[float] = field(
        default_factory=lambda: DEFAULT_HAND_MIDDLE_POSITIONS.copy()
    )
    hand_open_offsets: list[float] = field(default_factory=lambda: DEFAULT_HAND_OPEN_OFFSETS.copy())
    hand_close_offsets: list[float] = field(default_factory=lambda: DEFAULT_HAND_CLOSE_OFFSETS.copy())

    def __post_init__(self):
        super().__post_init__()
        for field_name in ("hand_middle_positions", "hand_open_offsets", "hand_close_offsets"):
            if len(getattr(self, field_name)) != 8:
                raise ValueError(f"{field_name} must contain 8 values")
