#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}"
MODEL_DIR="${MODEL_DIR:-${PROJECT_ROOT}/outputs/acp_train/amazinghand_evorl_round1_smolvla_acp_60k_bs4/checkpoints/060000/pretrained_model}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${PROJECT_ROOT}/outputs/hil_eval_blue}"
LEROBOT_RECORD_BIN="${LEROBOT_RECORD_BIN:-/home/sun/miniforge3/envs/amazinghand/bin/lerobot-human-inloop-record}"

DEVICE_ROOT="${DEVICE_ROOT:-/dev}"
ROBOT_PORT="${ROBOT_PORT:-${DEVICE_ROOT}/serial/by-id/usb-1a86_USB_Single_Serial_5B14114559-if00}"
HAND_PORT="${HAND_PORT:-${DEVICE_ROOT}/serial/by-id/usb-1a86_USB_Single_Serial_5B91045878-if00}"
TELEOP_PORT="${TELEOP_PORT:-${DEVICE_ROOT}/serial/by-id/usb-1a86_USB_Single_Serial_5B91045691-if00}"
CAMERA1_PATH="${CAMERA1_PATH:-${DEVICE_ROOT}/video0}"
CAMERA2_PATH="${CAMERA2_PATH:-${DEVICE_ROOT}/video2}"

RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M%S)}"
NUM_EPISODES="${NUM_EPISODES:-5}"
DRY_RUN="${DRY_RUN:-0}"
TASK_DESCRIPTION="${TASK_DESCRIPTION:-Put the blue block into the black box.}"
TASK_SLUG="${TASK_SLUG:-blue_pure}"
DATASET_NAME="eval_evorl_r1_${TASK_SLUG}_${RUN_ID}"
DATASET_REPO_ID="sun-robot/${DATASET_NAME}"
DATASET_ROOT="${OUTPUT_ROOT}/datasets/${DATASET_NAME}"
LOG_DIR="${OUTPUT_ROOT}/logs"
LOG_PATH="${LOG_DIR}/${DATASET_NAME}.log"

if [[ ! "${NUM_EPISODES}" =~ ^[1-9][0-9]*$ ]]; then
  echo "NUM_EPISODES must be a positive integer, got: ${NUM_EPISODES}" >&2
  exit 2
fi

if [[ ! -x "${LEROBOT_RECORD_BIN}" ]]; then
  echo "Recorder is not executable: ${LEROBOT_RECORD_BIN}" >&2
  exit 2
fi

if [[ ! -d "${MODEL_DIR}" ]]; then
  echo "Model directory does not exist: ${MODEL_DIR}" >&2
  exit 2
fi

for device_path in "${ROBOT_PORT}" "${HAND_PORT}" "${TELEOP_PORT}" "${CAMERA1_PATH}" "${CAMERA2_PATH}"; do
  if [[ ! -e "${device_path}" ]]; then
    echo "Required device does not exist: ${device_path}" >&2
    exit 2
  fi
done

if [[ -e "${DATASET_ROOT}" ]]; then
  echo "Dataset output already exists: ${DATASET_ROOT}" >&2
  echo "Set a different RUN_ID and try again." >&2
  exit 2
fi

mkdir -p "${LOG_DIR}" "$(dirname -- "${DATASET_ROOT}")"

ARGS=(
  --robot.type=amazinghand
  "--robot.port=${ROBOT_PORT}"
  "--robot.port_hand=${HAND_PORT}"
  --robot.id=arm
  --robot.disable_torque_on_disconnect=true
  --robot.max_relative_target=5.0
  --robot.hand_speed=6
  "--robot.cameras={camera1: {type: opencv, index_or_path: ${CAMERA1_PATH}, width: 640, height: 480, fps: 30}, camera2: {type: opencv, index_or_path: ${CAMERA2_PATH}, width: 640, height: 480, fps: 30}}"
  --teleop.type=so101_leader
  "--teleop.port=${TELEOP_PORT}"
  --teleop.id=leader
  "--policy.path=${MODEL_DIR}"
  --policy.device=cuda
  --acp_inference.enable=true
  --acp_inference.use_cfg=false
  --action_smoothing_alpha=0.18
  "--dataset.repo_id=${DATASET_REPO_ID}"
  "--dataset.root=${DATASET_ROOT}"
  "--dataset.single_task=${TASK_DESCRIPTION}"
  --dataset.fps=30
  --dataset.episode_time_s=30
  --dataset.reset_time_s=10
  "--dataset.num_episodes=${NUM_EPISODES}"
  --dataset.video=true
  --dataset.vcodec=h264
  --dataset.push_to_hub=false
  # Headless evaluation: avoid requiring a local Rerun Viewer executable.
  --display_data=false
  --play_sounds=false
)

echo "Evo-RL evaluation: ${TASK_DESCRIPTION}"
echo "  episodes: ${NUM_EPISODES}"
echo "  dataset:  ${DATASET_ROOT}"
echo "  log:      ${LOG_PATH}"
echo "  controls: s=success, f=failure, i=intervention, Esc=stop"

if [[ "${DRY_RUN}" == "1" ]]; then
  printf 'DRY_RUN command:'
  printf ' %q' "${LEROBOT_RECORD_BIN}" "${ARGS[@]}"
  printf '\n'
  exit 0
fi

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONUNBUFFERED=1

"${LEROBOT_RECORD_BIN}" "${ARGS[@]}" 2>&1 | tee "${LOG_PATH}"
