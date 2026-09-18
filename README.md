# Evo-RL-AmazingHand

将 Evo-RL 的真实机器人迭代式强化学习流程接入 SO-101 + AmazingHand，包含价值函数训练、Value/Advantage/Indicator 推理、Advantage-Conditioned Policy 训练、Human-in-the-Loop 数据采集和真机评测。

## 项目流程

```text
演示数据 + HIL rollout
        ↓
整理为一个 Evo-RL round
        ↓
训练 Value Function
        ↓
推理 value / advantage / indicator
        ↓
训练 Advantage-Conditioned Policy
        ↓
真机 HIL rollout
        ↓
进入下一轮
```

## 已实现内容

- `amazinghand` robot、teleoperator 和 processor。
- HIL 采集以及 episode success/failure 标签。
- value 训练与 value 推理。
- ACP indicator 注入策略任务文本。
- 离线 ACP 条件对比。
- 真机 HIL 评测脚本。
- 多轮数据准备脚本。

## 硬件

| 设备 | 示例路径 |
|---|---|
| SO-101 follower | `/dev/serial/by-id/...` |
| AmazingHand | `/dev/serial/by-id/...` |
| SO-101 leader | `/dev/serial/by-id/...` |
| Camera 1 | `/dev/video0` 或 `by-path` |
| Camera 2 | `/dev/video2` 或 `by-path` |

不要长期依赖 `/dev/ttyACM*`，USB 重插后编号会变化。

## 安装

```bash
git clone git@github.com:<USERNAME>/Evo-RL-AmazingHand.git
cd Evo-RL-AmazingHand

conda create -n evo-rl python=3.10 -y
conda activate evo-rl
pip install -e ".[amazinghand]"
```

检查机器人注册：

```bash
python -c "from lerobot.robots import make_robot_from_config; print('ok')"
```

## 主要目录

```text
src/lerobot/robots/amazinghand/                 AmazingHand robot
src/lerobot/teleoperators/amazinghand/          AmazingHand teleoperator
src/lerobot/processor/amazinghand_processor.py  动作处理
src/lerobot/rl/acp_*.py                          indicator 与 ACP 注入
src/lerobot/scripts/lerobot_value_train.py       value 训练
src/lerobot/scripts/lerobot_value_infer.py       value/advantage/indicator 推理
src/lerobot/scripts/lerobot_prepare_evorl_round.py
src/lerobot/scripts/lerobot_offline_acp_eval.py
run_evorl_blue_eval.sh                          蓝块任务 HIL 评测入口
outputs/                                        本机训练与评测产物，不提交 GitHub
```

## 准备一轮数据

```bash
python -m lerobot.scripts.lerobot_prepare_evorl_round \
  --demo-root=/path/to/demo_dataset \
  --hil-root=/path/to/hil_dataset \
  --output-root=outputs/datasets/<ROUND_NAME> \
  --output-repo-id=<HF_USERNAME_OR_ORG>/<ROUND_NAME>
```

数据准备脚本会：

- 合并 demonstration 与 HIL rollout；
- 保留 success/failure；
- 统一摄像头字段；
- 标记 demonstration 中的 policy action 为无效占位；
- 保留 HIL policy action；
- 修正并记录越界 hand action；
- 生成 `evorl_round_manifest.json`。

第一轮数据统计：

```text
episodes: 251
frames: 153095
success: 243
failure: 8
```

## 训练 Value Function

```bash
lerobot-value-train \
  --dataset.repo_id=<HF_USERNAME_OR_ORG>/<DATASET_NAME> \
  --dataset.root=outputs/datasets/<ROUND_NAME> \
  --value.type=pistar06 \
  --value.dtype=bfloat16 \
  --value.device=cuda \
  --value.push_to_hub=false \
  --batch_size=4 \
  --steps=60000 \
  --log_freq=20 \
  --save_checkpoint=true \
  --save_freq=5000 \
  --output_dir=outputs/value_train/<RUN_NAME> \
  --job_name=<RUN_NAME> \
  --wandb.enable=false
```

## Value / Advantage / Indicator 推理

```bash
lerobot-value-infer \
  --dataset.repo_id=<HF_USERNAME_OR_ORG>/<DATASET_NAME> \
  --dataset.root=outputs/datasets/<ROUND_NAME> \
  --inference.checkpoint_path=outputs/value_train/<RUN_NAME> \
  --runtime.device=cuda \
  --runtime.batch_size=64 \
  --acp.enable=true \
  --acp.n_step=50 \
  --acp.positive_ratio=0.3 \
  --acp.value_field=complementary_info.value \
  --acp.advantage_field=complementary_info.advantage \
  --acp.indicator_field=complementary_info.acp_indicator \
  --output_dir=outputs/value_infer/<RUN_NAME>
```

## 训练 ACP 策略

```bash
lerobot-train \
  --dataset.repo_id=<HF_USERNAME_OR_ORG>/<DATASET_NAME> \
  --dataset.root=outputs/datasets/<ROUND_NAME> \
  --policy.path=<BASE_POLICY_OR_CHECKPOINT> \
  --policy.device=cuda \
  --policy.push_to_hub=false \
  --rename_map='{"observation.images.top":"observation.images.camera1","observation.images.wrist":"observation.images.camera2"}' \
  --batch_size=4 \
  --steps=60000 \
  --acp.enable=true \
  --acp.indicator_field=complementary_info.acp_indicator \
  --acp.indicator_dropout_prob=0.3 \
  --save_checkpoint=true \
  --save_freq=5000 \
  --output_dir=outputs/acp_train/<RUN_NAME> \
  --job_name=<RUN_NAME> \
  --wandb.enable=false
```

`indicator_dropout_prob=0.3` 用于同时学习有标签和无标签条件。

## 离线 ACP 检查

```bash
python -m lerobot.scripts.lerobot_offline_acp_eval \
  --dataset.root=outputs/datasets/<ROUND_NAME> \
  --policy.path=outputs/acp_train/<RUN_NAME>/checkpoints/060000/pretrained_model \
  --num_samples=32 \
  --device=cuda \
  --output_dir=outputs/offline_eval/<RUN_NAME>
```

检查项：

- 动作 shape；
- NaN/Inf；
- hand action 是否在 0–100；
- positive / negative / untagged 三种提示是否有输出差异；
- 越界动作数量。

## HIL 真机采集与评测

设置 `PROJECT_ROOT` 和模型路径后运行：

```bash
MODEL_DIR=outputs/acp_train/<RUN_NAME>/checkpoints/060000/pretrained_model \
NUM_EPISODES=5 \
TASK_DESCRIPTION="Put the blue block into the black box." \
TASK_SLUG=blue_pure \
./run_evorl_blue_eval.sh
```

运行时按键：

```text
s = success
f = failure
i = intervention
Esc = stop
```

## 已完成的实验

- Value model：60K steps，最终附近 `loss≈3.0`。
- ACP policy：60K steps，最终 `loss≈0.014`。
- 离线评估：多组实验 `offline_pass=true`。
- positive 与 negative 条件输出存在可测差异。
- 已完成 blue 和 black-gray 任务的 HIL 数据集和视频。
- 当前真机闭环成功率仍需固定协议后统一统计。

## 视频

项目发布包内提供：

- `videos/evo-rl-amazinghand/evorl_hil_blue_side_by_side.mp4`
- `videos/evo-rl-amazinghand/evorl_hil_black_gray_side_by_side.mp4`

完整训练和 HIL 数据视频体积很大，不应提交 GitHub。

## 注意事项

- `outputs/value_train/`、`outputs/acp_train/` 和完整数据集不要提交 Git。
- 上传前先提交当前未跟踪脚本，形成稳定版本。
- 相机字段名必须和 policy checkpoint 一致。
- 启动 HIL 前确认没有旧的串口/相机进程占用设备。
- 真机测试前确认急停和工作空间内无人。
