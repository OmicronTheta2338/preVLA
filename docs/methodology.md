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
