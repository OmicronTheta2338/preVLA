# Tensor interfaces and source audit

## Frozen policy boundary

The implementation targets LeRobot v0.4.4. The policy processor adds the task newline, tokenizes language and applies feature-specific normalization. The base checkpoint defines three RGB camera keys under `observation.images.camera{1,2,3}`, each declared as 3 × 256 × 256. Supply a fixed ordered subset matching the task calibration. Provide float BCHW pixels in [0,1], a six-component `observation.state` and the task string. Use the checkpoint's processor statistics for state and output actions. [Processor](https://github.com/huggingface/lerobot/blob/v0.4.4/src/lerobot/policies/smolvla/processor_smolvla.py) · [Base configuration](https://huggingface.co/lerobot/smolvla_base/blob/main/config.json)

In this release, `prepare_images` takes the last temporal frame if present, follows configuration order for present cameras, resizes with padding to the configured 512 × 512 and maps to [-1,1]. The connector consumes vision hidden states and projects/resamples to text width. The backbone configuration has 16-pixel patches, spatial scale factor 4 and text width 960. This implies 64 × 960 projected tokens per full 512-square view. Verify these derived dimensions on the selected checkpoint. Extraction records actual camera lengths and the predictor derives width from the cache. The adapter accepts only valid fixed views. [Vision connector](https://github.com/huggingface/lerobot/blob/v0.4.4/src/lerobot/policies/smolvla/smolvlm_with_expert.py) · [Backbone configuration](https://huggingface.co/HuggingFaceTB/SmolVLM2-500M-Video-Instruct/blob/main/config.json)

The insertion point is the return of `embed_image` inside `embed_prefix`. Upstream multiplies these tokens by the square root of their width, expands the per-view mask, and assembles image, language and projected state tokens. State and action are padded internally to 32. The base config uses one observation step, up to 48 language tokens, 50 action steps and 10 denoising steps. Public postprocessed output for the arm is [B,50,6]. Use the chunk path to avoid a second action queue. [Policy, prefix assembly and sampler](https://github.com/huggingface/lerobot/blob/v0.4.4/src/lerobot/policies/smolvla/modeling_smolvla.py)

## Predictor and cache contract

| Quantity | Shape | Meaning |
|---|---|---|
| tokens | B,H,N,D | Unscaled connector outputs, camera-major then upstream spatial order |
| state | B,H,S | Measured state normalized with training statistics |
| previous_action | B,H,A | Applied commands in training normalization, shifted one frame |
| seconds | B | Quantized future interval in seconds |
| prediction, target | B,N,D | Same camera layout and connector space |
| policy batch | dictionary | Processed language IDs/mask and most recent state for frozen decoder |

Episode archives hold [T,N,D], [T,S], [T,A], and monotonically increasing int64 timestamps [T] in milliseconds. Action at row i is applied after exposure i. The first history starts at frame 1 to supply the prior command. The sampler rejects timing gaps and excludes incomplete histories and targets. Offline collection must resample on the control grid or split at dropped frames. Keep raw exposure and application times separately. Cache provenance must identify checkpoint revision, preprocessing and normalization digest, ordered camera names and token counts, and joint/action convention. Supply this immutable identifier to the writer. Separate episode metadata should retain instruction, target ID, seed, calibration and split identity.

## Decoder integration gate

Implement the PrefixDecoder callable by factoring the pinned upstream prefix builder to accept either images or a sequence of unscaled projected view tokens. Split the prediction by the extraction lengths. Reuse special-token handling, padding, attention masks, state projection, prefix KV cache, diffusion sampler, action slicing and processor postprocessing. Avoid mutable global forward hooks in the worker. At k=0 compare prefix values, masks and denoised chunks to the unmodified policy with identical noise and dtype; record tolerances and maximum error. Verify camera removal or reordering fails schema validation. The state token describes the latest measurement even when the vision token is forecast. Evaluate this temporal mismatch explicitly.

## Time and chunk ownership

One control-loop owner calls submit, poll and buffer.pop. A request carries a stable snapshot. The worker must finish consuming outputs, including CUDA synchronization or CPU transfer, before returning a hardware command chunk. An integer tick indexes the actuator time grid. Delay is a lower bound on capture-to-release time, rounded up to the next tick. The current scheduler assumes capture and submission on the same tick. Replay with synthetic delay uses tick-based release, so it does not sleep the control thread.

A reactive chunk starts at capture; an anticipated chunk starts at the forecast tick. On late completion the buffer discards elapsed entries. A replacement retains older commands only until its first usable tick. An entirely expired chunk leaves existing commands available. An empty pop means hold the last safe setpoint and count an underrun. The environment adapter owns this hold. Poll once per tick before popping and request the next plan while queued actions remain. Permit one outstanding request and close the worker at episode end. Instantiate a fresh scheduler after reset. With unsynchronized real capture, extend the scheduler to use exposure timestamps, include transport and command dispatch in the horizon, and log actual application time.
