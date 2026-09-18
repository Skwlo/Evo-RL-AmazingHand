from __future__ import annotations

import logging
import time
from functools import cached_property

import numpy as np

try:
    from rustypot import Scs0009PyController
except ImportError:  # pragma: no cover
    Scs0009PyController = None

from lerobot.cameras.utils import make_cameras_from_configs
from lerobot.motors import Motor, MotorCalibration, MotorNormMode
from lerobot.motors.feetech import FeetechMotorsBus, OperatingMode
from lerobot.processor import RobotAction, RobotObservation
from lerobot.utils.decorators import check_if_already_connected, check_if_not_connected

from ..robot import Robot
from ..utils import ensure_safe_goal_position
from .amazinghand_utils import (
    HAND_MOTOR_IDS,
    clamp_hand_percent,
    hand_percent_to_joint_positions,
    joint_positions_to_hand_percent,
)
from .config_amazinghand import (
    AmazingHandRobotConfig,
)

logger = logging.getLogger(__name__)

class AmazingHandRobot(Robot):
    config_class = AmazingHandRobotConfig
    name = "amazinghand"

    def __init__(self, config: AmazingHandRobotConfig):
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
            },
            calibration=self.calibration,
        )
        self.cameras = make_cameras_from_configs(config.cameras)
        if Scs0009PyController is None:
            raise ImportError("rustypot is required for AmazingHand support")
        self.hand = Scs0009PyController(
            serial_port=self.config.port_hand,
            baudrate=1_000_000,
            timeout=0.05,
        )
        self._hand_connected = False
        self._hand_ids = list(HAND_MOTOR_IDS)
        self._last_arm_observation = {f"joint_{i}.pos": 0.0 for i in range(1, 6)}
        self._last_hand_read_monotonic = 0.0
        self._last_hand_joint_positions_deg = hand_percent_to_joint_positions(
            100.0,
            config.hand_middle_positions,
            config.hand_open_offsets,
            config.hand_close_offsets,
        )

    @property
    def _motors_ft(self) -> dict[str, type]:
        return {f"{motor}.pos": float for motor in self.bus.motors}

    @property
    def _hand_ft(self) -> dict[str, type]:
        return {"hand_percent.pos": float}

    @property
    def _cameras_ft(self) -> dict[str, tuple]:
        return {cam: (self.config.cameras[cam].height, self.config.cameras[cam].width, 3) for cam in self.cameras}

    @cached_property
    def observation_features(self) -> dict[str, type | tuple]:
        return {**self._motors_ft, **self._hand_ft, **self._cameras_ft}

    @cached_property
    def action_features(self) -> dict[str, type]:
        return {**self._motors_ft, **self._hand_ft}

    @property
    def is_connected(self) -> bool:
        return self.bus.is_connected and self._hand_connected and all(cam.is_connected for cam in self.cameras.values())

    @check_if_already_connected
    def connect(self, calibrate: bool = True) -> None:
        self.bus.connect()
        if not self.is_calibrated and calibrate:
            self.calibrate()
        for cam in self.cameras.values():
            cam.connect()
        self.configure()
        self._apply_hand_torque(True)
        self._configure_hand()
        self._prime_hand_state()
        self._hand_connected = True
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

        logger.info(f"\nRunning calibration for {self}")
        self.bus.disable_torque()
        for motor in self.bus.motors:
            self.bus.write("Operating_Mode", motor, OperatingMode.POSITION.value)

        input("Move the right arm to the middle of its range of motion and press ENTER...")
        homing_offsets = self.bus.set_half_turn_homings()
        range_mins, range_maxes = self.bus.record_ranges_of_motion(list(self.bus.motors))

        self.calibration = {}
        for motor, m in self.bus.motors.items():
            self.calibration[motor] = MotorCalibration(
                id=m.id,
                drive_mode=0,
                homing_offset=homing_offsets[motor],
                range_min=range_mins[motor],
                range_max=range_maxes[motor],
            )
        self.bus.write_calibration(self.calibration)
        self._save_calibration()
        print(f"Calibration saved to {self.calibration_fpath}")

    def configure(self) -> None:
        self.bus.disable_torque()
        self.bus.configure_motors()
        for motor in self.bus.motors:
            self.bus.write("Operating_Mode", motor, OperatingMode.POSITION.value)

    def _apply_hand_torque(self, enabled: bool) -> None:
        value = 1 if enabled else 0
        try:
            self.hand.sync_write_torque_enable(self._hand_ids, [value] * len(self._hand_ids))
        except Exception:
            logger.warning("AmazingHand torque toggle failed; continuing.", exc_info=True)

    def _configure_hand(self) -> None:
        try:
            self.hand.sync_write_goal_speed(self._hand_ids, [self.config.hand_speed] * len(self._hand_ids))
        except Exception:
            logger.warning("AmazingHand speed configuration failed; continuing.", exc_info=True)

    def _prime_hand_state(self) -> None:
        try:
            hand_positions_deg = self._read_hand_positions_deg()
            self._last_hand_joint_positions_deg = hand_positions_deg
            self._last_hand_read_monotonic = time.perf_counter()
        except Exception:
            logger.debug("AmazingHand initial state read failed; using open-hand fallback.", exc_info=True)

    def _read_hand_positions_deg(self) -> list[float]:
        try:
            positions = self.hand.sync_read_present_position(self._hand_ids)
            if isinstance(positions, dict):
                return [float(np.rad2deg(positions[motor_id])) for motor_id in self._hand_ids]
            if isinstance(positions, (list, tuple)) and len(positions) == len(self._hand_ids):
                return [float(np.rad2deg(pos)) for pos in positions]
        except Exception:
            logger.debug("AmazingHand bulk read failed; using cached hand state.", exc_info=True)
        return self._last_hand_joint_positions_deg

    def _get_cached_hand_positions_deg(self) -> list[float]:
        now = time.perf_counter()
        if now - self._last_hand_read_monotonic < self.config.hand_poll_interval_s:
            return self._last_hand_joint_positions_deg

        try:
            hand_positions_deg = self._read_hand_positions_deg()
            self._last_hand_joint_positions_deg = hand_positions_deg
            self._last_hand_read_monotonic = now
        except Exception:
            logger.debug("AmazingHand observation read failed; using last known hand state.", exc_info=True)

        return self._last_hand_joint_positions_deg

    @check_if_not_connected
    def get_observation(self) -> RobotObservation:
        start = time.perf_counter()
        try:
            obs_dict = self.bus.sync_read("Present_Position", num_retry=1)
            obs_dict = {f"{motor}.pos": val for motor, val in obs_dict.items()}
            self._last_arm_observation = obs_dict.copy()
        except Exception:
            logger.warning("Right arm observation read failed; using empty arm observation.", exc_info=True)
            obs_dict = self._last_arm_observation.copy()
        try:
            hand_positions_deg = self._get_cached_hand_positions_deg()
        except Exception:
            hand_positions_deg = self._last_hand_joint_positions_deg
        obs_dict["hand_percent.pos"] = joint_positions_to_hand_percent(
            hand_positions_deg,
            self.config.hand_middle_positions,
            self.config.hand_open_offsets,
            self.config.hand_close_offsets,
        )
        dt_ms = (time.perf_counter() - start) * 1e3
        logger.debug(f"{self} read state: {dt_ms:.1f}ms")
        for cam_key, cam in self.cameras.items():
            try:
                obs_dict[cam_key] = cam.read_latest()
            except Exception:
                logger.warning("Camera read failed for %s; keeping previous frame if available.", cam_key, exc_info=True)
                latest = getattr(cam, "latest_frame", None)
                obs_dict[cam_key] = latest
        return obs_dict

    @check_if_not_connected
    def send_action(self, action: RobotAction) -> RobotAction:
        goal_pos = {key.removesuffix(".pos"): val for key, val in action.items() if key.endswith(".pos")}
        arm_goal_pos = {k: v for k, v in goal_pos.items() if k.startswith("joint_")}
        if self.config.max_relative_target is not None and arm_goal_pos:
            try:
                present_pos = self.bus.sync_read("Present_Position", list(arm_goal_pos), num_retry=1)
                goal_present_pos = {key: (g_pos, present_pos[key]) for key, g_pos in arm_goal_pos.items()}
                arm_goal_pos = ensure_safe_goal_position(goal_present_pos, self.config.max_relative_target)
            except Exception:
                logger.warning("Right arm safety check failed; sending unclamped target.", exc_info=True)
        if arm_goal_pos:
            try:
                self.bus.sync_write("Goal_Position", arm_goal_pos, num_retry=1)
            except Exception:
                logger.warning("Right arm goal write failed; continuing.", exc_info=True)

        if "hand_percent" in goal_pos or "gripper" in goal_pos:
            hand_percent = goal_pos.get("hand_percent", goal_pos.get("gripper", 0.0))
            hand_percent = clamp_hand_percent(float(hand_percent))
            hand_goal_deg = hand_percent_to_joint_positions(
                hand_percent,
                self.config.hand_middle_positions,
                self.config.hand_open_offsets,
                self.config.hand_close_offsets,
            )
        else:
            hand_goal_deg = None

        if hand_goal_deg is not None:
            hand_goal_rad = [float(np.deg2rad(pos)) for pos in hand_goal_deg]
            try:
                self.hand.sync_write_goal_position(self._hand_ids, hand_goal_rad)
                self._last_hand_joint_positions_deg = hand_goal_deg
                self._last_hand_read_monotonic = time.perf_counter()
            except Exception:
                logger.warning("AmazingHand goal write failed; continuing.", exc_info=True)

        sent = {f"{motor}.pos": val for motor, val in arm_goal_pos.items()}
        if hand_goal_deg is not None:
            sent["hand_percent.pos"] = float(hand_percent)
        return sent

    @check_if_not_connected
    def disconnect(self):
        try:
            self.bus.disconnect(self.config.disable_torque_on_disconnect)
        except Exception:
            logger.warning("Right arm disconnect raised; continuing.", exc_info=True)
        if self.config.disable_torque_on_disconnect:
            self._apply_hand_torque(False)
        for cam in self.cameras.values():
            try:
                cam.disconnect()
            except Exception:
                logger.warning("Camera disconnect raised; continuing.", exc_info=True)
        self._hand_connected = False
        logger.info(f"{self} disconnected.")
