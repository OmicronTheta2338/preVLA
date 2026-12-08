# preVLA · Latent anticipation for vision–language–action policies

A vision–language–action (VLA) policy can issue commands continuously and still act on stale visual evidence. Asynchronous action chunking lets a robot execute one sequence of commands while the policy computes the next. A ball rolling across a table, however, keeps moving between camera exposure and actuation. preVLA asks whether forecasting what the policy will see at the expected execution time improves interception beyond the benefit of asynchronous execution alone.

This project uses SmolVLA, a 450M-parameter policy, and an SO-101 arm tasked with intercepting a rolling object named in a natural-language instruction such as “intercept the red ball”. A small recurrent network forecasts spatial features from SmolVLA’s vision connector. These features can condition the pretrained action expert directly, avoiding the cost of synthesising and re-encoding a future image. The predictor represents the whole scene across camera views, leaving target selection to the language-conditioned policy. Explicit tracking and extrapolation of the named object provide a classical comparison.

## Latency-conditioned visual prediction

At control tick $i$, the frozen vision encoder and connector map each camera view to a sequence of spatial tokens. Let $Z_i \in \mathbb{R}^{N \times D}$ collect those tokens in a fixed camera and spatial order, $q_i$ denote the measured joint state and $a_{i-1}$ the command applied before that observation. For control period $p$ and estimated exposure-to-actuation delay $L$, both in seconds, the first eligible execution tick is $i+k$, where $k=\lceil L/p\rceil$. Given $H$ observations, the predictor estimates

$$
\widehat Z_{i+k} = Z_i + kp\, f_\theta\!\left((Z_j,q_j,a_{j-1})_{j=i-H+1}^{i},\,kp\right).
$$

Each spatial position has its own recurrent state. A gated recurrent unit (GRU) shares weights across positions and cameras. At each history step it receives the projected local token, the mean of the projected scene tokens, the joint state, the preceding command and the forecast interval. Its readout estimates a change per second in connector space. Multiplication by $kp$ makes the forecast exactly equal to the observed tokens at zero delay.

```mermaid
flowchart TD
    frames["Camera frames"] --> vision["Frozen SmolVLA · vision encoder and connector"]
    vision -->|Spatial token history| forecast["preVLA · trainable residual GRU"]
    history["Joint and action histories · estimated delay"] --> forecast
    forecast -->|Forecast visual tokens| prefix["Frozen SmolVLA · multimodal prefix"]
    task["Instruction and latest measured joint state"] --> prefix
    prefix --> expert["Frozen SmolVLA · flow-matching action expert"]
    expert -->|Action chunk| buffer["Timestamped command buffer → SO-101"]
```

The proposed insertion point is the unscaled connector output, before SmolVLA assembles its multimodal prefix. Only the visual tokens are forecast. Language tokens and the most recent measured state enter the prefix through the usual policy path. The action expert samples a chunk whose first command is assigned to the forecast tick. If inference finishes late, the buffer discards commands whose execution ticks have passed. [Tensor interfaces and LeRobot source audit](docs/architecture.md)

## Training from demonstrations

The demonstration protocol uses a simulated SO-101 in MuJoCo. An expert with access to object identities and poses selects a reachable intercept point for the named object and follows it using bounded inverse kinematics. Demonstrations pair timestamped camera frames and joint measurements with the commands actually applied. Privileged object state serves the expert and the evaluator. The predictor learns from observations available to the robot.

Training and validation episodes are separated by scene seed before sampling overlapping windows. The frozen encoder and connector supply both the cached input histories and the future targets. Only the predictor parameters are optimised. The reference configuration uses four observations at 20 Hz and a 48-unit GRU. Delays of 0, 50, 100 and 200 ms correspond to targets zero, one, two and four ticks ahead. A training window ends at tick $i$ and draws its target from tick $i+k$ within the same episode.

The objective combines mean squared error across token components with mean token-wise cosine distance, weighted by 0.1. The two terms penalise errors in feature values and direction. Offline evaluation compares the forecast with token persistence and linear extrapolation from the last two observations at each horizon. A stationary background can dominate whole-frame error even when the representation misses the moving target, so interception success is the primary closed-loop outcome.

## Interception experiment

The proposed comparison pairs scene seeds, instructions and delay traces across conditions. Each trial presents a named target and a distractor. Success requires tool contact with the target during the scoring interval and no tool contact with the distractor.

| Condition | Information used to choose commands | Execution during inference |
|---|---|---|
| Synchronous reactive SmolVLA | Visual tokens at exposure | Hold the last setpoint while the scene advances, then start the new chunk |
| Asynchronous reactive SmolVLA | Same tokens at exposure | Continue the buffered plan and skip elapsed slots in the new chunk |
| Asynchronous preVLA | Tokens forecast for the expected actuation tick | Continue the buffered plan and align the new chunk to the forecast tick |
| Classical predictive control | Track the instructed colour in calibrated views and extrapolate its tabletop position at constant velocity | Command a bounded inverse-kinematics update towards the predicted intercept |

The two reactive conditions measure the effect of asynchronous execution. The two asynchronous conditions test the additional effect of anticipation under a common request cadence, chunk length, expiry rule and delay budget. To distinguish the learned forecast from the change in chunk alignment, a persistence control can supply $Z_i$ at the same forecast tick as preVLA. All VLA comparisons require the same frozen checkpoint and a check that it can follow the interception instruction at zero added delay.

Alongside success, the protocol records distractor contacts, closest tool-to-target distance, the fraction of ticks without a usable command, and realised latency including predictor computation. Paired differences across scene seeds quantify uncertainty. Physical transfer depends on matching camera geometry, joint conventions, rolling friction and measured actuation delay to the SO-101. [Experimental protocol](docs/methodology.md)

## Implementation status

The predictor, episode cache and window sampler, training loop, asynchronous scheduler, action buffer and trial metrics are implemented. Synthetic tests cover temporal alignment, checkpoint reload, chunk timing and the policy interface. The connector adapter and MuJoCo joint binding still require validation with the selected checkpoint and arm scene. End-to-end evaluation also requires prefix substitution, recorded demonstrations and a closed-loop trial runner. This repository reports no interception results.

## References

- Shukor, M. et al. (2025). [SmolVLA: A Vision-Language-Action Model for Affordable and Efficient Robotics](https://arxiv.org/abs/2506.01844).
- Black, K., Galliker, M. Y. and Levine, S. (2025). [Real-Time Execution of Action Chunking Flow Policies](https://arxiv.org/abs/2506.07339).
- Bardes, A. et al. (2024). [Revisiting Feature Prediction for Learning Visual Representations from Video](https://ai.meta.com/research/publications/revisiting-feature-prediction-for-learning-visual-representations-from-video/).
