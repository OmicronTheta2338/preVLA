# latent-anticipation

A rolling object moves between camera exposure and execution of a robot command. This project investigates whether a small recurrent network can forecast the visual tokens consumed by SmolVLA at the expected execution time. The experimental platform is an SO-101 arm with a stationary base, a tabletop and distinguishable rolling objects. An instruction such as “intercept the red ball” identifies the target in the presence of a distractor.

## Model

Let $Z_i$ be the spatial tokens from the frozen vision connector, $q_i$ the measured joints, and $a_{i-1}$ the last applied command. For control period $p$ and exposure-to-actuation delay estimate $L$, the target is $k=\lceil L/p\rceil$ ticks ahead. The predictor computes

$$\widehat Z_{i+k}= Z_i + kp\, f_\theta\left((Z_j,q_j,a_{j-1})_{j=i-H+1}^{i},kp\right).$$

Time in this equation is in seconds. Each token has a recurrent state with shared GRU weights. Pooled scene features, proprioception and previous commands provide context. The residual parameterization gives an exact identity at zero delay. Training uses frozen future connector outputs as supervision. The proposed decoder pairs predicted visual tokens with the instruction and latest available measured state, then samples a chunk with SmolVLA's flow expert.
