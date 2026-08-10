# Experimental protocol

## Task and demonstrations

Use an SO-101 digital twin with measured link, joint-limit and actuator conventions. Record the asset license and revision. Bind five arm hinges and a tool-center site through ArmKinematics. Calibrate the separately commanded gripper. Create a tabletop scene with free rolling bodies, stable contact parameters and cameras corresponding to the chosen checkpoint views. Set angular and linear initial velocities consistently for rolling. Resolve language by sampling an unambiguous object attribute and naming it in the instruction. Counterbalance color, spawn side, travel direction and prompt across targets.

The proposed expert uses simulator object identities and poses. Select an intercept point on the instructed object's trajectory inside the arm's reachable region. Account for arm travel time, advance the bounded position IK at each control tick, and reject failed, unreachable or limit-saturated demonstrations with recorded reasons. ArmKinematics returns a joint target. The scene driver must map it to actuator controls, integrate fixed physics substeps, and sample sensors and contacts. Log RGB, instruction, measured joints, actual applied commands, object IDs and monotonic timestamps. Keep privileged state in a separate expert/evaluation stream.

End a trial at a fixed deadline or on a predeclared terminal contact. Define an interception as contact between the designated tool geometry and the instructed rolling object within the scoring interval. Ignore ball/table contact. Count any tool/distractor contact as failure. Also record minimum tool-to-target surface distance in metres at physics rate. Fix geometry pairs, scoring interval and simultaneous-contact precedence before generating trials.
