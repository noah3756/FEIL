# FEIL Policy

FEIL is a torque-aware imitation learning policy package for LeRobot. It extends an ACT-style action
chunking policy with a force/torque feature branch so the model can condition action prediction on visual
observations, robot proprioception, and a short history window of joint torque signals.

## Compatibility

This package is written for the LeRobot policy API used by:

- LeRobot version: `0.5.1`
- Python: `>=3.12`
- Policy base class: `lerobot.policies.pretrained.PreTrainedPolicy`
- Config registry: `lerobot.configs.policies.PreTrainedConfig`

The package is intended to live under:

```text
src/lerobot/policies/FEIL/
```

It registers the policy as:

```yaml
policy:
  type: FEIL
```

## Model Overview

FEIL predicts an action chunk from multimodal observations:

- visual observations are encoded with a ResNet backbone;
- `observation.state` is projected as the proprioceptive robot-state token;
- `observation.torque` provides a joint torque window with shape `(torque_dim, window_size)`;
- each torque channel is converted to MFCC features;
- joint MFCC features are concatenated and encoded with a TDNN;
- the torque embedding is fused with the robot-state token;
- the transformer decoder predicts a chunk of future actions.

The policy supports the standard LeRobot methods:

- `forward(batch)`: training/validation loss computation.
- `predict_action_chunk(batch)`: chunk prediction for evaluation.
- `select_action(batch)`: queued single-action selection for environment rollout.
- `reset()`: clears the inference action queue or temporal ensemble state.

## Files

- `configuration_FEIL.py`: policy configuration registered as `FEIL`.
- `modeling_FEIL.py`: `FEILPolicy` and the torque-aware action chunking model.
- `processor_FEIL.py`: default LeRobot pre/post processor factory.
- `force_features.py`: MFCC extraction and TDNN torque encoder.

## Required Dataset Features

The dataset or environment must expose:

| Key | Type | Shape | Description |
| --- | --- | --- | --- |
| `observation.state` | `FeatureType.STATE` | `(state_dim,)` | Robot proprioceptive state. |
| `observation.torque` | `FeatureType.STATE` | `(torque_dim, window_size)` | Joint torque history window. |
| `observation.images.*` | `FeatureType.VISUAL` | `(C, H, W)` | One or more camera views. |
| `action` | `FeatureType.ACTION` | `(action_dim,)` | Target action. |

`observation.environment_state` can be used instead of visual features when no camera input is available.

The torque key defaults to `observation.torque` and can be changed:

```bash
policy.torque_feature_key=your.torque.key
```

## Configuration

Minimal policy configuration:

```yaml
policy:
  type: FEIL
  chunk_size: 100
  n_action_steps: 100
  torque_feature_key: observation.torque
```

Architecture parameters:

| Parameter | Default | Description |
| --- | ---: | --- |
| `vision_backbone` | `resnet18` | Torchvision ResNet backbone. |
| `pretrained_backbone_weights` | `ResNet18_Weights.IMAGENET1K_V1` | Backbone initialization weights. |
| `replace_final_stride_with_dilation` | `false` | Whether to dilate the final ResNet block. |
| `dim_model` | `512` | Transformer hidden dimension and torque embedding size. |
| `n_heads` | `8` | Transformer attention heads. |
| `dim_feedforward` | `3200` | Transformer feedforward hidden dimension. |
| `n_encoder_layers` | `4` | Transformer encoder depth. |
| `n_decoder_layers` | `1` | Transformer decoder depth. |
| `dropout` | `0.1` | Transformer dropout. |

VAE and training parameters:

| Parameter | Default | Description |
| --- | ---: | --- |
| `use_vae` | `true` | Enables the conditional VAE training objective. |
| `latent_dim` | `32` | Latent variable dimension. |
| `n_vae_encoder_layers` | `4` | VAE encoder depth. |
| `kl_weight` | `10.0` | KL loss weight. |
| `optimizer_lr` | `1e-5` | Default optimizer learning rate. |
| `optimizer_weight_decay` | `1e-4` | Default AdamW weight decay. |
| `optimizer_lr_backbone` | `1e-5` | Backbone learning rate. |

Torque MFCC parameters:

| Parameter | Default | Description |
| --- | ---: | --- |
| `mfcc_frame_length` | `16` | Samples per MFCC frame. |
| `mfcc_frame_step` | `4` | Frame stride in samples. |
| `mfcc_num_mel_filters` | `15` | Number of Mel filters. |
| `mfcc_sampling_rate` | `125` | Torque sampling rate used by the MFCC transform. |
| `mfcc_num_ceps` | `5` | Number of retained cepstral coefficients per torque channel. |
| `mfcc_f0` | `60` | Mel conversion break frequency. |
| `mfcc_m0` | `1` | Mel conversion scale factor. |

Inference parameters:

| Parameter | Default | Description |
| --- | ---: | --- |
| `n_obs_steps` | `1` | Number of observation steps. Only `1` is currently supported. |
| `chunk_size` | `100` | Number of future actions predicted per model call. |
| `n_action_steps` | `100` | Number of queued actions consumed before the next model call. |
| `temporal_ensemble_coeff` | `null` | Enables ACT temporal ensembling when set. |

## Torque Dimensions

The TDNN input dimension is computed as:

```text
torque_dim * mfcc_num_ceps
```

`torque_dim` comes from the LeRobot feature shape of `policy.input_features[torque_feature_key]`, and
`mfcc_num_ceps` is configurable. Batch size is not fixed; FEIL uses the batch dimension provided by the
LeRobot dataloader or rollout processor.

`window_size` must be at least `mfcc_frame_length`.

## Integration Notes

For LeRobot `0.5.1`, the package needs these registrations in the main LeRobot source tree:

- import `FEILConfig` from `lerobot.policies.FEIL.configuration_FEIL`;
- expose `FEILConfig` in `lerobot.policies.__init__`;
- route `policy.type == "FEIL"` to `FEILConfig` in `lerobot.policies.factory.make_policy_config`;
- route `FEILConfig` to `make_FEIL_pre_post_processors` in `lerobot.policies.factory.make_pre_post_processors`.

The model expects the standard LeRobot `action_is_pad` mask during training.
