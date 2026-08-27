from __future__ import annotations

from dataclasses import asdict, dataclass, field

from lerobot.configs.types import FeatureType, PipelineFeatureType, PolicyFeature
from lerobot.robots.amazinghand.amazinghand_utils import (
    HAND_PERCENT_KEY,
    clamp_hand_percent,
)

from .core import RobotAction
from .pipeline import ProcessorStepRegistry, RobotActionProcessorStep

@dataclass
@ProcessorStepRegistry.register("amazinghand_teleop_to_robot_action")
class AmazingHandTeleopToRobotActionProcessorStep(RobotActionProcessorStep):
    source_motor_names: list[str] = field(
        default_factory=lambda: [
            "shoulder_pan",
            "shoulder_lift",
            "elbow_flex",
            "wrist_flex",
            "wrist_roll",
        ]
    )
    target_motor_names: list[str] = field(default_factory=lambda: [f"joint_{i}" for i in range(1, 6)])
    source_hand_name: str = "gripper"
    target_hand_name: str = HAND_PERCENT_KEY
    source_open_percent: float = 100.0
    source_close_percent: float = 0.0
    target_open_percent: float = 100.0
    target_close_percent: float = 0.0

    def action(self, action: RobotAction) -> RobotAction:
        processed: RobotAction = {}

        for source_name, target_name in zip(self.source_motor_names, self.target_motor_names, strict=False):
            source_key = f"{source_name}.pos"
            target_key = f"{target_name}.pos"
            if source_key in action:
                processed[target_key] = action[source_key]
            elif target_key in action:
                processed[target_key] = action[target_key]

        hand_key = f"{self.source_hand_name}.pos"
        hand_percent_key = f"{self.target_hand_name}.pos"
        raw_hand = action.get(hand_key, action.get(hand_percent_key))
        if raw_hand is None:
            raw_hand = self.source_open_percent
        source_span = self.source_open_percent - self.source_close_percent
        openness = 1.0 if abs(source_span) < 1e-9 else (float(raw_hand) - self.source_close_percent) / source_span
        target_span = self.target_open_percent - self.target_close_percent
        hand_percent = self.target_close_percent + target_span * openness
        processed[hand_percent_key] = float(clamp_hand_percent(hand_percent))
        return processed

    def get_config(self):
        return asdict(self)

    def transform_features(self, features):
        for source_name in self.source_motor_names:
            features[PipelineFeatureType.ACTION].pop(f"{source_name}.pos", None)
        features[PipelineFeatureType.ACTION].pop(f"{self.source_hand_name}.pos", None)
        for target_name in self.target_motor_names:
            features[PipelineFeatureType.ACTION][f"{target_name}.pos"] = PolicyFeature(
                type=FeatureType.ACTION,
                shape=(1,),
            )
        features[PipelineFeatureType.ACTION][f"{self.target_hand_name}.pos"] = PolicyFeature(
            type=FeatureType.ACTION,
            shape=(1,),
        )
        return features
