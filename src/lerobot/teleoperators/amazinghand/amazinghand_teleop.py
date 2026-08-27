from __future__ import annotations

import logging
import time
from functools import cached_property

from lerobot.motors import Motor, MotorNormMode
from lerobot.motors.feetech import FeetechMotorsBus
from lerobot.processor import RobotAction
from lerobot.robots.amazinghand.amazinghand_utils import clamp_hand_percent
from lerobot.utils.decorators import check_if_already_connected, check_if_not_connected

from ..teleoperator import Teleoperator
from .config_amazinghand_teleop import AmazingHandTeleopConfig

logger = logging.getLogger(__name__)


class AmazingHandTeleop(Teleoperator):
    config_class = AmazingHandTeleopConfig
    name = "amazinghand_teleop"

    def __init__(self, config: AmazingHandTeleopConfig):
        super().__init__(config)
        self.config = config
        norm_mode = MotorNormMode.DEGREES if config.use_degrees else MotorNormMode.RANGE_M100_100
        self.bus = FeetechMotorsBus(
            port=self.config.port,
            motors={
                "joint_1": Motor(1, "sts3215", norm_mode),
                "joint_2": Motor(2, "sts3215", norm_mode),
                "joint_3": Motor(3, "sts3215", norm_mode),
                "joint_4": Motor(4, "sts3215", norm_mode),
                "joint_5": Motor(5, "sts3215", norm_mode),
                "gripper": Motor(6, "sts3215", MotorNormMode.RANGE_0_100),
            },
            calibration=self.calibration,
        )

    @cached_property
    def action_features(self) -> dict[str, type]:
        return {f"{motor}.pos": float for motor in self.bus.motors}

    @cached_property
    def feedback_features(self) -> dict[str, type]:
        return {}

    @property
    def is_connected(self) -> bool:
        return self.bus.is_connected

    @check_if_already_connected
    def connect(self, calibrate: bool = True) -> None:
        self.bus.connect()
        if not self.is_calibrated and calibrate:
            self.calibrate()
        self.configure()
        logger.info(f"{self} connected.")

    @property
    def is_calibrated(self) -> bool:
        return self.bus.is_calibrated

    def calibrate(self) -> None:
        if self.calibration:
            user_input = input(
                f"Press ENTER to use existing calibration for {self.id}, or type 'c' and press ENTER to run new calibration: "
            )
            if user_input.strip().lower() != "c":
                self.bus.write_calibration(self.calibration)
                return

        self.bus.disable_torque()
        for motor in self.bus.motors:
            self.bus.write("Operating_Mode", motor, 3)
        input("Move the left arm to the middle of its range and press ENTER...")
        homing_offsets = self.bus.set_half_turn_homings()
        range_mins, range_maxes = self.bus.record_ranges_of_motion(list(self.bus.motors))
        from lerobot.motors import MotorCalibration

        self.calibration = {
            motor: MotorCalibration(
                id=m.id,
                drive_mode=0,
                homing_offset=homing_offsets[motor],
                range_min=range_mins[motor],
                range_max=range_maxes[motor],
            )
            for motor, m in self.bus.motors.items()
        }
        self.bus.write_calibration(self.calibration)
        self._save_calibration()
        print(f"Calibration saved to {self.calibration_fpath}")

    def configure(self) -> None:
        self.bus.disable_torque()
        self.bus.configure_motors()
        for motor in self.bus.motors:
            self.bus.write("Operating_Mode", motor, 3)

    def setup_motors(self) -> None:
        raise NotImplementedError

    @check_if_not_connected
    def get_action(self) -> RobotAction:
        start = time.perf_counter()
        action = self.bus.sync_read("Present_Position")
        action = {f"{motor}.pos": val for motor, val in action.items()}
        hand = clamp_hand_percent(float(action.get("gripper.pos", 0.0)))
        action["gripper.pos"] = hand
        dt_ms = (time.perf_counter() - start) * 1e3
        logger.debug(f"{self} read action: {dt_ms:.1f}ms")
        return action

    def send_feedback(self, feedback: dict[str, float]) -> None:
        raise NotImplementedError

    @check_if_not_connected
    def disconnect(self) -> None:
        self.bus.disconnect()
        logger.info(f"{self} disconnected.")
