# Experimental protocol

## Task and demonstrations

Use an SO-101 digital twin with measured link, joint-limit and actuator conventions. Record the asset license and revision. Bind five arm hinges and a tool-center site through ArmKinematics. Calibrate the separately commanded gripper. Create a tabletop scene with free rolling bodies, stable contact parameters and cameras corresponding to the chosen checkpoint views. Set angular and linear initial velocities consistently for rolling. Resolve language by sampling an unambiguous object attribute and naming it in the instruction. Counterbalance color, spawn side, travel direction and prompt across targets.

The proposed expert uses simulator object identities and poses. Select an intercept point on the instructed object's trajectory inside the arm's reachable region. Account for arm travel time, advance the bounded position IK at each control tick, and reject failed, unreachable or limit-saturated demonstrations with recorded reasons. ArmKinematics returns a joint target. The scene driver must map it to actuator controls, integrate fixed physics substeps, and sample sensors and contacts. Log RGB, instruction, measured joints, actual applied commands, object IDs and monotonic timestamps. Keep privileged state in a separate expert/evaluation stream.

End a trial at a fixed deadline or on a predeclared terminal contact. Define an interception as contact between the designated tool geometry and the instructed rolling object within the scoring interval. Ignore ball/table contact. Count any tool/distractor contact as failure. Also record minimum tool-to-target surface distance in metres at physics rate. Fix geometry pairs, scoring interval and simultaneous-contact precedence before generating trials.

## Training and validation

1. Split by episode and physical scene seed before fitting statistics or extracting overlapping windows. Reserve distinct launch conditions and instruction paraphrases for generalization tests. Save the manifest with each run.
2. Freeze the selected task policy in evaluation mode. Stream frames through extract_tokens in small batches; write one archive per episode. Store half-precision visual tokens after checking reconstruction error against float32. At three 64-token views of width 960 this costs about 0.35 MiB per frame, excluding metadata. Budget disk before collection.
3. For each endpoint and admissible integer horizon, regress its future token array using mean squared component error plus 0.1 times mean token cosine distance. The target is detached and loss accumulation uses float32. Every valid window/horizon pair appears once per epoch, so longer episodes and shorter horizons contribute more pairs. State and action preprocessing must match online inference.
4. Select the checkpoint by aggregate validation loss. Report MSE and cosine distance separately at each horizon against persistence and last-two-frame latent extrapolation. Inspect moving-object regions separately when masks are available; a static background can dominate whole-frame error.
5. Use the selected predictor without gradient updates during control. Only closed-loop evaluation measures whether a gain in representation accuracy improves interception.

## Comparisons and timing controls

| Condition | Observation and timing | Action rule |
|---|---|---|
| Synchronous reactive | Latest frame at request, actuator holds during inference | Start fresh chunk on return and execute a fixed prefix |
| Asynchronous reactive | Same frozen policy and request cadence as anticipation | Continue old plan during compute, discard elapsed slots |
| Asynchronous anticipation | Same frames, compute budget and action expiry | Place predicted chunk at its expected actuation tick |
| Classical predictive | Instruction selects tracked color, calibrated image-to-table mapping | Extrapolate observed target motion and solve bounded IK |

A privileged classical controller using simulator positions is an expert ceiling and requires a separate label. Evaluate synchronous and asynchronous policies under the same total delay distribution, including predictor cost. Report realized latency percentiles alongside the configured lower bound. Replay identical delay traces and simulator seeds per condition, fix chunk length, action rate, horizon estimate, warm-up, hold behavior, camera input and prompt. Keep physics advancing during blocking inference in the synchronous condition. Include startup ticks in the primary underrun measure and report steady-state values separately.

Start with 0, 50, 100 and 200 ms added/controlled delay at 20 Hz; distinguish a zero-added-delay run from instantaneous inference. Follow with held-out jitter traces and biased estimates. For variable delays, extend the scheduler to separate estimated horizon from realized release time. Stratify by object speed, target ambiguity and capture-to-contact time. Report success and distractor rates per episode, closest distance and missed ticks per total ticks. Estimate paired differences with intervals from resampling scene seeds; overlapping windows are not independent replicates. Ablate action history, proprioception and horizon conditioning while holding the training split and parameter budget fixed.

## Development milestones

1. **Checkpoint parity.** Pin Hub revisions, confirm connector shapes on one real observation, implement PrefixDecoder and match zero-horizon actions under fixed noise.
2. **Scene and expert.** Validate joint conversion and timebase, inspect rolling/contact traces, record a small replayable expert corpus and measure reachable-task coverage.
3. **Offline prediction.** Audit split isolation and cache provenance, profile memory on the RTX 5060, establish a competent frozen reactive task policy and measure horizon-wise latent error.
4. **Closed loop.** Implement the shared trial runner and visual tracker, measure runtime overhead, then run paired delay sweeps and ablations.
5. **Physical transfer.** Calibrate with recorded SO-101 trajectories and compare timing and action conventions before collecting bounded interception trials.
