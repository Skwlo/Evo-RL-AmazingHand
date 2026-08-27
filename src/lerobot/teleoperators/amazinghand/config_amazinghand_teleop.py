from dataclasses import dataclass

from ..config import TeleoperatorConfig


@TeleoperatorConfig.register_subclass("amazinghand_teleop")
@dataclass
class AmazingHandTeleopConfig(TeleoperatorConfig):
    port: str
    use_degrees: bool = True
