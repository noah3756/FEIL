#!/usr/bin/env python

from dataclasses import dataclass, field

from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.types import FeatureType, NormalizationMode, PolicyFeature
from lerobot.optim.optimizers import AdamWConfig
from lerobot.utils.constants import ACTION

OBS_TORQUE = "observation.torque"


@PreTrainedConfig.register_subclass("FEIL")
@dataclass
class FEILConfig(PreTrainedConfig):
    """Configuration for FEIL, a torque-augmented ACT policy.

    FEIL keeps the original torque_act algorithm structure: visual observations and robot state are encoded
    with an ACT-style CVAE, while a short joint torque window is converted to MFCC features and encoded with
    a TDNN before being fused with the robot-state token.
    """

    n_obs_steps: int = 1
    chunk_size: int = 100
    n_action_steps: int = 100

    torque_feature_key: str = OBS_TORQUE

    normalization_mapping: dict[str, NormalizationMode] = field(
        default_factory=lambda: {
            "VISUAL": NormalizationMode.MEAN_STD,
            "STATE": NormalizationMode.MEAN_STD,
            "ACTION": NormalizationMode.MEAN_STD,
        }
    )

    vision_backbone: str = "resnet18"
    pretrained_backbone_weights: str | None = "ResNet18_Weights.IMAGENET1K_V1"
    replace_final_stride_with_dilation: int = False

    pre_norm: bool = False
    dim_model: int = 512
    n_heads: int = 8
    dim_feedforward: int = 3200
    feedforward_activation: str = "relu"
    n_encoder_layers: int = 4
    n_decoder_layers: int = 1

    use_vae: bool = True
    latent_dim: int = 32
    n_vae_encoder_layers: int = 4

    temporal_ensemble_coeff: float | None = None
    dropout: float = 0.1
    kl_weight: float = 10.0

    optimizer_lr: float = 1e-5
    optimizer_weight_decay: float = 1e-4
    optimizer_lr_backbone: float = 1e-5

    mfcc_frame_length: int = 16
    mfcc_frame_step: int = 4
    mfcc_num_mel_filters: int = 15
    mfcc_sampling_rate: int = 125
    mfcc_num_ceps: int = 5
    mfcc_f0: int = 60
    mfcc_m0: int = 1

    def __post_init__(self):
        super().__post_init__()

        if not self.vision_backbone.startswith("resnet"):
            raise ValueError(f"`vision_backbone` must be one of the ResNet variants. Got {self.vision_backbone}.")
        if self.temporal_ensemble_coeff is not None and self.n_action_steps > 1:
            raise NotImplementedError("`n_action_steps` must be 1 when using temporal ensembling.")
        if self.n_action_steps > self.chunk_size:
            raise ValueError(
                f"`n_action_steps` must be <= `chunk_size`. Got {self.n_action_steps} and {self.chunk_size}."
            )
        if self.n_obs_steps != 1:
            raise ValueError(f"Multiple observation steps are not handled yet. Got n_obs_steps={self.n_obs_steps}.")

    @property
    def torque_feature(self) -> PolicyFeature | None:
        if not self.input_features:
            return None
        return self.input_features.get(self.torque_feature_key)

    def get_optimizer_preset(self) -> AdamWConfig:
        return AdamWConfig(lr=self.optimizer_lr, weight_decay=self.optimizer_weight_decay)

    def get_scheduler_preset(self) -> None:
        return None

    def validate_features(self) -> None:
        if not self.image_features and not self.env_state_feature:
            raise ValueError("FEIL requires at least one image feature or an environment-state feature.")
        if not self.robot_state_feature:
            raise ValueError("FEIL requires `observation.state` as the robot proprioceptive state.")
        if not self.torque_feature:
            raise ValueError(f"FEIL requires `{self.torque_feature_key}` in input_features.")
        if self.torque_feature.type is not FeatureType.STATE:
            raise ValueError(f"`{self.torque_feature_key}` must use FeatureType.STATE.")
        if not self.action_feature:
            raise ValueError(f"FEIL requires `{ACTION}` in output_features.")
        if len(self.torque_feature.shape) != 2:
            raise ValueError(
                f"`{self.torque_feature_key}` must have shape (torque_dim, window_size). "
                f"Got {self.torque_feature.shape}."
            )

    @property
    def observation_delta_indices(self) -> None:
        return None

    @property
    def action_delta_indices(self) -> list[int]:
        return list(range(self.chunk_size))

    @property
    def reward_delta_indices(self) -> None:
        return None
