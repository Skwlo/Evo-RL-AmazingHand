# Demonstration Videos

This directory contains small side-by-side HIL demonstration videos suitable for GitHub.

| File | Task | Duration | Size |
|---|---|---:|---:|
| `evo-rl-amazinghand/evorl_hil_blue_side_by_side.mp4` | Put the blue block into the black box | 8.4 s | 1.7 MB |
| `evo-rl-amazinghand/evorl_hil_black_gray_side_by_side.mp4` | Put the black block into the gray box | 18.1 s | 3.6 MB |

Each video combines the `camera1` and `camera2` streams horizontally. The left view is `camera1`, and the right view is `camera2`.

## Source Runs

- Blue block: `eval_evorl_r1_blue_ema022_test_20260902_200156`
- Black-gray: `eval_evorl_r1_black_gray_ema018_20260902_200458`
- Policy: `amazinghand_evorl_round1_smolvla_acp_60k_bs4/checkpoints/060000`
- Action smoothing alpha: `0.22` for blue, `0.18` for black-gray

These clips are presentation samples. Full rollout datasets and training checkpoints are intentionally excluded from Git.

## Regenerate

Example:

```bash
ffmpeg -y \
  -i camera1.mp4 \
  -i camera2.mp4 \
  -filter_complex '[0:v]scale=640:480,setpts=PTS-STARTPTS[a];[1:v]scale=640:480,setpts=PTS-STARTPTS[b];[a][b]hstack=inputs=2[v]' \
  -map '[v]' -c:v libx264 -pix_fmt yuv420p -movflags +faststart -an \
  output_side_by_side.mp4
```
