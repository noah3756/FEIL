#!/usr/bin/env python

from collections import deque
from itertools import chain

import einops
import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812
import torchvision
from torch import Tensor, nn
from torchvision.models._utils import IntermediateLayerGetter
from torchvision.ops.misc import FrozenBatchNorm2d

from lerobot.policies.FEIL.configuration_FEIL import FEILConfig
from lerobot.policies.FEIL.force_features import ForceMFCCExtractor, TDNNForceEncoder
from lerobot.policies.act.modeling_act import (
    ACTDecoder,
    ACTEncoder,
    ACTSinusoidalPositionEmbedding2d,
    ACTTemporalEnsembler,
    create_sinusoidal_pos_embedding,
)
from lerobot.policies.pretrained import PreTrainedPolicy
from lerobot.utils.constants import ACTION, OBS_ENV_STATE, OBS_IMAGES, OBS_STATE


class FEILPolicy(PreTrainedPolicy):
    """LeRobot policy wrapper for FEIL."""

    config_class = FEILConfig
    name = "FEIL"

    def __init__(self, config: FEILConfig, **kwargs):
        super().__init__(config)
        config.validate_features()
        self.config = config
        self.model = FEIL(config)

        if config.temporal_ensemble_coeff is not None:
            self.temporal_ensembler = ACTTemporalEnsembler(config.temporal_ensemble_coeff, config.chunk_size)

        self.reset()

    def get_optim_params(self) -> list[dict]:
        return [
            {
                "params": [
                    p
                    for name, p in self.named_parameters()
                    if not name.startswith("model.backbone") and p.requires_grad
                ]
            },
            {
                "params": [
                    p for name, p in self.named_parameters() if name.startswith("model.backbone") and p.requires_grad
                ],
                "lr": self.config.optimizer_lr_backbone,
            },
        ]

    def reset(self):
        if self.config.temporal_ensemble_coeff is not None:
            self.temporal_ensembler.reset()
        else:
            self._action_queue = deque([], maxlen=self.config.n_action_steps)

    @torch.no_grad()
    def select_action(self, batch: dict[str, Tensor]) -> Tensor:
        self.eval()

        if self.config.temporal_ensemble_coeff is not None:
            actions = self.predict_action_chunk(batch)
            return self.temporal_ensembler.update(actions)

        if len(self._action_queue) == 0:
            actions = self.predict_action_chunk(batch)[:, : self.config.n_action_steps]
            self._action_queue.extend(actions.transpose(0, 1))
        return self._action_queue.popleft()

    @torch.no_grad()
    def predict_action_chunk(self, batch: dict[str, Tensor]) -> Tensor:
        self.eval()
        if self.config.image_features:
            batch = dict(batch)
            batch[OBS_IMAGES] = [batch[key] for key in self.config.image_features]
        return self.model(batch)[0]

    def forward(self, batch: dict[str, Tensor]) -> tuple[Tensor, dict]:
        if self.config.image_features:
            batch = dict(batch)
            batch[OBS_IMAGES] = [batch[key] for key in self.config.image_features]

        actions_hat, (mu_hat, log_sigma_x2_hat) = self.model(batch)

        l1_loss = (
            F.l1_loss(batch[ACTION], actions_hat, reduction="none") * ~batch["action_is_pad"].unsqueeze(-1)
        ).mean()

        loss_dict = {"l1_loss": l1_loss.item()}
        if self.config.use_vae:
            mean_kld = (
                (-0.5 * (1 + log_sigma_x2_hat - mu_hat.pow(2) - log_sigma_x2_hat.exp())).sum(-1).mean()
            )
            loss_dict["kld_loss"] = mean_kld.item()
            loss = l1_loss + mean_kld * self.config.kl_weight
        else:
            loss = l1_loss

        return loss, loss_dict


class FEIL(nn.Module):
    """Torque-augmented ACT network.

    The torque branch follows the original implementation:
    torque window -> per-joint MFCC -> concatenate joints -> TDNNForceEncoder -> add to qpos embedding.
    """

    def __init__(self, config: FEILConfig):
        super().__init__()
        self.config = config
        action_dim = config.action_feature.shape[0]
        state_dim = config.robot_state_feature.shape[0]
        torque_dim = config.torque_feature.shape[0]

        if config.use_vae:
            self.vae_encoder = ACTEncoder(config, is_vae_encoder=True)
            self.vae_encoder_cls_embed = nn.Embedding(1, config.dim_model)
            self.vae_encoder_robot_state_input_proj = nn.Linear(state_dim, config.dim_model)
            self.vae_encoder_action_input_proj = nn.Linear(action_dim, config.dim_model)
            self.vae_encoder_torque_input_proj = TDNNForceEncoder(
                torque_dim * config.mfcc_num_ceps, config.dim_model, output_dim=config.dim_model
            )
            self.vae_encoder_latent_output_proj = nn.Linear(config.dim_model, config.latent_dim * 2)
            self.register_buffer(
                "vae_encoder_pos_enc",
                create_sinusoidal_pos_embedding(2 + config.chunk_size, config.dim_model).unsqueeze(0),
            )

        if config.image_features:
            backbone_model = getattr(torchvision.models, config.vision_backbone)(
                replace_stride_with_dilation=[False, False, config.replace_final_stride_with_dilation],
                weights=config.pretrained_backbone_weights,
                norm_layer=FrozenBatchNorm2d,
            )
            self.backbone = IntermediateLayerGetter(backbone_model, return_layers={"layer4": "feature_map"})

        self.encoder = ACTEncoder(config)
        self.decoder = ACTDecoder(config)

        self.encoder_robot_state_input_proj = nn.Linear(state_dim, config.dim_model)
        self.encoder_torque_input_proj = TDNNForceEncoder(
            torque_dim * config.mfcc_num_ceps,
            config.dim_model,
            output_dim=config.dim_model,
        )
        self.encoder_latent_input_proj = nn.Linear(config.latent_dim, config.dim_model)
        if config.env_state_feature:
            self.encoder_env_state_input_proj = nn.Linear(config.env_state_feature.shape[0], config.dim_model)
        if config.image_features:
            self.encoder_img_feat_input_proj = nn.Conv2d(backbone_model.fc.in_features, config.dim_model, kernel_size=1)

        n_1d_tokens = 2
        if config.env_state_feature:
            n_1d_tokens += 1
        self.encoder_1d_feature_pos_embed = nn.Embedding(n_1d_tokens, config.dim_model)
        if config.image_features:
            self.encoder_cam_feat_pos_embed = ACTSinusoidalPositionEmbedding2d(config.dim_model // 2)

        self.decoder_pos_embed = nn.Embedding(config.chunk_size, config.dim_model)
        self.action_head = nn.Linear(config.dim_model, action_dim)

        self.mfcc_extractor = ForceMFCCExtractor(
            frame_length=config.mfcc_frame_length,
            frame_step=config.mfcc_frame_step,
            sampling_rate=config.mfcc_sampling_rate,
            num_mel_filters=config.mfcc_num_mel_filters,
            num_ceps=config.mfcc_num_ceps,
            f0=config.mfcc_f0,
            m0=config.mfcc_m0,
        )

        self._reset_parameters()

    def _reset_parameters(self):
        for p in chain(self.encoder.parameters(), self.decoder.parameters()):
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def _extract_torque_mfcc(self, torque_window: Tensor) -> Tensor:
        if torque_window.ndim != 3:
            raise ValueError(
                f"`{self.config.torque_feature_key}` must have shape (batch, torque_dim, window_size). "
                f"Got {tuple(torque_window.shape)}."
            )

        batch_size, torque_dim, _ = torque_window.shape
        torque_np = torque_window.detach().cpu().numpy()
        torque_mfcc = []
        for batch_idx in range(batch_size):
            joint_mfcc = []
            for joint_idx in range(torque_dim):
                joint_mfcc.append(self.mfcc_extractor.extract(torque_np[batch_idx, joint_idx]))
            torque_mfcc.append(torch.from_numpy(np.concatenate(joint_mfcc, axis=1).astype("float32")))

        return torch.stack(torque_mfcc, dim=0).to(device=torque_window.device, dtype=torch.float32)

    def forward(self, batch: dict[str, Tensor]) -> tuple[Tensor, tuple[Tensor, Tensor] | tuple[None, None]]:
        if self.config.use_vae and self.training:
            assert ACTION in batch, "actions must be provided when using the variational objective in training mode."

        batch_size = batch[OBS_IMAGES][0].shape[0] if OBS_IMAGES in batch else batch[OBS_ENV_STATE].shape[0]
        torque_mfcc = self._extract_torque_mfcc(batch[self.config.torque_feature_key])

        if self.config.use_vae and ACTION in batch and self.training:
            cls_embed = einops.repeat(self.vae_encoder_cls_embed.weight, "1 d -> b 1 d", b=batch_size)
            robot_state_embed = self.vae_encoder_robot_state_input_proj(batch[OBS_STATE]).unsqueeze(1)
            torque_embed = self.vae_encoder_torque_input_proj(torque_mfcc)
            action_embed = self.vae_encoder_action_input_proj(batch[ACTION])
            vae_encoder_input = torch.cat([cls_embed, robot_state_embed + torque_embed, action_embed], axis=1)

            pos_embed = self.vae_encoder_pos_enc.clone().detach()
            cls_joint_is_pad = torch.full((batch_size, 2), False, device=batch[OBS_STATE].device)
            key_padding_mask = torch.cat([cls_joint_is_pad, batch["action_is_pad"]], axis=1)

            cls_token_out = self.vae_encoder(
                vae_encoder_input.permute(1, 0, 2),
                pos_embed=pos_embed.permute(1, 0, 2),
                key_padding_mask=key_padding_mask,
            )[0]
            latent_pdf_params = self.vae_encoder_latent_output_proj(cls_token_out)
            mu = latent_pdf_params[:, : self.config.latent_dim]
            log_sigma_x2 = latent_pdf_params[:, self.config.latent_dim :]
            latent_sample = mu + log_sigma_x2.div(2).exp() * torch.randn_like(mu)
        else:
            mu = log_sigma_x2 = None
            latent_sample = torch.zeros([batch_size, self.config.latent_dim], dtype=torch.float32).to(
                batch[OBS_STATE].device
            )

        robot_state_token = self.encoder_robot_state_input_proj(batch[OBS_STATE])
        torque_token = self.encoder_torque_input_proj(torque_mfcc).squeeze(1)

        encoder_in_tokens = [self.encoder_latent_input_proj(latent_sample), robot_state_token + torque_token]
        encoder_in_pos_embed = list(self.encoder_1d_feature_pos_embed.weight.unsqueeze(1))

        if self.config.env_state_feature:
            encoder_in_tokens.append(self.encoder_env_state_input_proj(batch[OBS_ENV_STATE]))

        if self.config.image_features:
            for img in batch[OBS_IMAGES]:
                cam_features = self.backbone(img)["feature_map"]
                cam_pos_embed = self.encoder_cam_feat_pos_embed(cam_features).to(dtype=cam_features.dtype)
                cam_features = self.encoder_img_feat_input_proj(cam_features)
                encoder_in_tokens.extend(list(einops.rearrange(cam_features, "b c h w -> (h w) b c")))
                encoder_in_pos_embed.extend(list(einops.rearrange(cam_pos_embed, "b c h w -> (h w) b c")))

        encoder_in_tokens = torch.stack(encoder_in_tokens, axis=0)
        encoder_in_pos_embed = torch.stack(encoder_in_pos_embed, axis=0)

        encoder_out = self.encoder(encoder_in_tokens, pos_embed=encoder_in_pos_embed)
        decoder_in = torch.zeros(
            (self.config.chunk_size, batch_size, self.config.dim_model),
            dtype=encoder_in_pos_embed.dtype,
            device=encoder_in_pos_embed.device,
        )
        decoder_out = self.decoder(
            decoder_in,
            encoder_out,
            encoder_pos_embed=encoder_in_pos_embed,
            decoder_pos_embed=self.decoder_pos_embed.weight.unsqueeze(1),
        )

        actions = self.action_head(decoder_out.transpose(0, 1))
        return actions, (mu, log_sigma_x2)
