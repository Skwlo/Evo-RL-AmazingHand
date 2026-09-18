from __future__ import annotations

import os
import subprocess
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "run_evorl_blue_eval.sh"


def test_blue_eval_script_passes_complete_arguments_and_writes_log(tmp_path: Path) -> None:
    model_dir = tmp_path / "model"
    model_dir.mkdir()

    device_paths = {}
    for name in ("robot", "hand", "leader", "camera1", "camera2"):
        path = tmp_path / name
        path.touch()
        device_paths[name] = path

    fake_recorder = tmp_path / "fake-recorder"
    fake_recorder.write_text('#!/usr/bin/env bash\nprintf "ARG=%s\\n" "$@"\n')
    fake_recorder.chmod(0o755)

    output_root = tmp_path / "outputs"
    env = {
        **os.environ,
        "LEROBOT_RECORD_BIN": str(fake_recorder),
        "MODEL_DIR": str(model_dir),
        "OUTPUT_ROOT": str(output_root),
        "ROBOT_PORT": str(device_paths["robot"]),
        "HAND_PORT": str(device_paths["hand"]),
        "TELEOP_PORT": str(device_paths["leader"]),
        "CAMERA1_PATH": str(device_paths["camera1"]),
        "CAMERA2_PATH": str(device_paths["camera2"]),
        "RUN_ID": "unit",
        "NUM_EPISODES": "5",
    }

    result = subprocess.run(
        ["bash", str(SCRIPT)],
        cwd=REPO_ROOT,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "ARG=--robot.port=" + str(device_paths["robot"]) in result.stdout
    assert "ARG=--policy.path=" + str(model_dir) in result.stdout
    assert "ARG=--dataset.repo_id=sun-robot/eval_evorl_r1_blue_pure_unit" in result.stdout
    assert "ARG=--dataset.num_episodes=5" in result.stdout
    assert "ARG=--dataset.single_task=Put the blue block into the black box." in result.stdout

    log_path = output_root / "logs" / "eval_evorl_r1_blue_pure_unit.log"
    assert log_path.is_file()
    assert "ARG=--dataset.num_episodes=5" in log_path.read_text()


def test_blue_eval_dry_run_does_not_invoke_recorder(tmp_path: Path) -> None:
    model_dir = tmp_path / "model"
    model_dir.mkdir()

    device_paths = {}
    for name in ("robot", "hand", "leader", "camera1", "camera2"):
        path = tmp_path / name
        path.touch()
        device_paths[name] = path

    invocation_marker = tmp_path / "recorder-was-invoked"
    fake_recorder = tmp_path / "fake-recorder"
    fake_recorder.write_text(f'#!/usr/bin/env bash\ntouch "{invocation_marker}"\n')
    fake_recorder.chmod(0o755)

    env = {
        **os.environ,
        "DRY_RUN": "1",
        "LEROBOT_RECORD_BIN": str(fake_recorder),
        "MODEL_DIR": str(model_dir),
        "OUTPUT_ROOT": str(tmp_path / "outputs"),
        "ROBOT_PORT": str(device_paths["robot"]),
        "HAND_PORT": str(device_paths["hand"]),
        "TELEOP_PORT": str(device_paths["leader"]),
        "CAMERA1_PATH": str(device_paths["camera1"]),
        "CAMERA2_PATH": str(device_paths["camera2"]),
        "RUN_ID": "dry",
    }

    result = subprocess.run(
        ["bash", str(SCRIPT)],
        cwd=REPO_ROOT,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "DRY_RUN command:" in result.stdout
    assert not invocation_marker.exists()


def test_blue_eval_default_camera_mapping_matches_training_views(tmp_path: Path) -> None:
    model_dir = tmp_path / "model"
    model_dir.mkdir()

    device_root = tmp_path / "dev"
    serial_root = device_root / "serial" / "by-id"
    serial_root.mkdir(parents=True)
    for serial_id in (
        "usb-1a86_USB_Single_Serial_5B14114559-if00",
        "usb-1a86_USB_Single_Serial_5B91045878-if00",
        "usb-1a86_USB_Single_Serial_5B91045691-if00",
    ):
        (serial_root / serial_id).touch()
    (device_root / "video0").touch()
    (device_root / "video2").touch()

    fake_recorder = tmp_path / "fake-recorder"
    fake_recorder.write_text('#!/usr/bin/env bash\nprintf "ARG=%s\\n" "$@"\n')
    fake_recorder.chmod(0o755)

    env = {
        **os.environ,
        "DEVICE_ROOT": str(device_root),
        "LEROBOT_RECORD_BIN": str(fake_recorder),
        "MODEL_DIR": str(model_dir),
        "OUTPUT_ROOT": str(tmp_path / "outputs"),
        "RUN_ID": "camera-map",
        "NUM_EPISODES": "1",
    }
    for override in ("ROBOT_PORT", "HAND_PORT", "TELEOP_PORT", "CAMERA1_PATH", "CAMERA2_PATH"):
        env.pop(override, None)

    result = subprocess.run(
        ["bash", str(SCRIPT)],
        cwd=REPO_ROOT,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    camera_arg = next(line for line in result.stdout.splitlines() if line.startswith("ARG=--robot.cameras="))
    assert f"camera1: {{type: opencv, index_or_path: {device_root}/video0" in camera_arg
    assert f"camera2: {{type: opencv, index_or_path: {device_root}/video2" in camera_arg
