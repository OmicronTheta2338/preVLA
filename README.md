# latent-anticipation

A rolling object moves between camera exposure and execution of a robot command. This project investigates whether a small recurrent network can forecast the visual tokens consumed by SmolVLA at the expected execution time. The experimental platform is an SO-101 arm with a stationary base, a tabletop and distinguishable rolling objects. An instruction such as “intercept the red ball” identifies the target in the presence of a distractor.

## Model

Let $Z_i$ be the spatial tokens from the frozen vision connector, $q_i$ the measured joints, and $a_{i-1}$ the last applied command. For control period $p$ and exposure-to-actuation delay estimate $L$, the target is $k=\lceil L/p\rceil$ ticks ahead. The predictor computes

$$\widehat Z_{i+k}= Z_i + kp\, f_\theta\left((Z_j,q_j,a_{j-1})_{j=i-H+1}^{i},kp\right).$$

Time in this equation is in seconds. Each token has a recurrent state with shared GRU weights. Pooled scene features, proprioception and previous commands provide context. The residual parameterization gives an exact identity at zero delay. Training uses frozen future connector outputs as supervision. The proposed decoder pairs predicted visual tokens with the instruction and latest available measured state, then samples a chunk with SmolVLA's flow expert.

```mermaid
flowchart LR
    arm["SO-101 and rolling objects"] --> camera["Camera frames"]
    camera --> encoder["Frozen vision encoder and connector"]
    encoder --> history["Ordered visual token history"]
    arm --> joints["Joint state and applied commands"]
    history --> gru["Latency-conditioned GRU"]
    joints --> gru
    clock["Estimated exposure-to-actuation delay"] --> gru
    gru --> prefix["SmolVLA multimodal prefix"]
    instruction["Instruction and measured state"] --> prefix
    prefix --> expert["Frozen action expert"]
    expert --> buffer["Timestamped action buffer"]
    buffer --> arm
    encoder --> cache["Episode cache and future targets"]
    cache --> loss["Offline latent regression"]
    gru --> loss
```

## Implementation status

| Area | Available | Remaining integration |
|---|---|---|
| Representation | Source-aligned connector extraction, fixed-view cache, GRU, residual decoder, MSE and cosine loss | Checkpoint-backed extraction and prefix substitution parity |
| Data and training | Episode validation, memory-mapped windows, train/validation loop, best weights and configuration | Record demonstrations and build split manifests |
| Control | Single-worker scheduler, tick-addressed replacement chunks, configurable minimum delay, policy composition | Actuator conversion, measured delay estimator and hardware clock alignment |
| Environment | MuJoCo joint/site binding, bounded damped IK, constant-velocity extrapolation | Licensed SO-101 scene, cameras, rolling/contact dynamics, expert rollout recorder |
| Evaluation | Trial success, distractor contact, distance and buffer underrun aggregation | Paired closed-loop baseline runner and recorded trials |

Only weight-independent paths have synthetic tests. The MuJoCo binding and checkpoint-backed policy have not been exercised. There are no experimental results.

## Setup and use

Use Python 3.11 or 3.12 and install PyTorch for the target CPU or CUDA environment. From the repository root:

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -e .
python -m unittest discover -s tests -v
```

Install the optional integration dependencies with `python -m pip install -e '.[robot]'` on the integration machine. Supply complete episode archives in `data/cache/{train,val}/<episode-id>.pt` using `save_episode`. Each episode ID belongs to one split. After collecting and caching demonstrations, run:

```sh
train-anticipation configs/workstation.toml data/cache runs/best.pt --device cuda
```

The 8 GB workstation configuration uses four history frames, a 48-unit GRU, a microbatch of one and a single-process loader. Encoding and predictor training are separate jobs. The training process maps caches from disk and loads no VLA weights. Measure peak allocated GPU memory with a representative camera layout before increasing batch size.

## Experiment and transfer plan

Compare synchronous reactive SmolVLA, asynchronous reactive chunk execution, classical constant-velocity tracking with IK, and asynchronous latent anticipation across a delay sweep. Measure target-only interception, nearest approach and underruns under paired scene seeds. Verify target selection and reachability in the zero-added-delay condition first. A task-adapted reference policy may be needed if the pretrained checkpoint cannot follow interception instructions. Freeze the same reference checkpoint for every VLA comparison.

For transfer, calibrate camera geometry, joint signs and units, gripper opening and command latency on the physical arm. Estimate rolling friction, actuation lag and timing jitter from held-out measurements. Randomize their simulation counterparts within measured ranges. Evaluate offline on real trajectories before low-speed physical trials with bounded workspace and a stop control.

[Tensor interfaces and upstream source audit](docs/architecture.md) · [Training protocol, controls and development roadmap](docs/methodology.md)

## References

- Shukor et al. (2025). *SmolVLA: A Vision-Language-Action Model for Affordable and Efficient Robotics*. Introduces the reference policy and its asynchronous execution design. [Paper](https://arxiv.org/abs/2506.01844)
- Black et al. (2025). *Real-Time Execution of Action Chunking Flow Policies*. Describes inference-time chunk continuity through inpainting, a related treatment of execution delay. [Paper](https://arxiv.org/abs/2506.07339)
