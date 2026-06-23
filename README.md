# FEIL Policy

FEIL 是 `01_remote_control_admittance/src/torque_act` 中扭矩增强多模态模仿学习算法的 LeRobot policy 适配版。

它保留原始算法主路径：

- 图像观测由 ACT 风格的 ResNet backbone 编码；
- `observation.state` 作为机器人本体状态；
- `observation.torque` 是短时关节扭矩窗口，形状为 `(torque_dim, window_size)`；
- 每个关节扭矩窗口提取 MFCC；
- 各关节 MFCC 沿特征维拼接后送入 TDNN；
- 扭矩 embedding 与机器人状态 token 相加，分别用于 VAE encoder 和 action decoder 路径；
- 输出符合 LeRobot `PreTrainedPolicy` 接口的 action chunk。

## 文件

- `configuration_FEIL.py`: 注册为 `policy.type=FEIL` 的 LeRobot 配置。
- `modeling_FEIL.py`: `FEILPolicy` 和扭矩增强 ACT 模型。
- `processor_FEIL.py`: LeRobot pre/post processor。
- `force_features.py`: MFCC 和 TDNN 扭矩特征模块。

## 必需特征

数据集或环境必须提供：

- `observation.state`: 机器人状态，`FeatureType.STATE`，形状 `(state_dim,)`。
- `observation.torque`: 扭矩窗口，`FeatureType.STATE`，形状 `(torque_dim, window_size)`。
- 至少一个视觉特征，例如 `observation.images.*`，或 `observation.environment_state`。
- `action`: 动作标签，`FeatureType.ACTION`，形状 `(action_dim,)`。

默认扭矩 key 是 `observation.torque`，可以覆盖：

```bash
policy.torque_feature_key=your.torque.key
```

## 参数状态

原始代码中有两处关键写死参数，这里已经改成 LeRobot 兼容形式：

- `batch_size=8` 不再写死。FEIL 从输入 batch 的第 0 维动态读取 batch size，因此可用于训练 dataloader 和单步推理。
- `input_dim = state_dim * 5` 不再直接写死。FEIL 使用 `torque_dim * mfcc_num_ceps`，其中 `torque_dim` 来自 `observation.torque` 的 feature shape，`mfcc_num_ceps` 默认是 `5`。如果你的扭矩维度仍是 8，则输入维度仍为 `8 * 5 = 40`，与原实现一致。

仍保留为默认配置值、但可在 policy config 中覆盖的参数：

```yaml
policy:
  type: FEIL
  chunk_size: 100
  n_action_steps: 100
  torque_feature_key: observation.torque
  kl_weight: 10.0
  dim_model: 512
  n_heads: 8
  n_encoder_layers: 4
  n_decoder_layers: 1
  mfcc_frame_length: 16
  mfcc_frame_step: 4
  mfcc_num_mel_filters: 15
  mfcc_sampling_rate: 125
  mfcc_num_ceps: 5
  mfcc_f0: 60
  mfcc_m0: 1
```

仍保留为实现常量、目前未暴露到 `FEILConfig` 的参数：

- TDNN 卷积结构：`kernel_size=5`、`stride=1`、`padding=2`，与原 `force_process/tdnn.py` 一致。
- TDNN 第二层隐藏宽度默认 `512`，与原实现一致。
- VAE encoder 中 `[CLS]` 和状态 token 的数量固定为 2，这是由模型结构决定的，不是数据 batch 参数。

## 使用注意

`window_size` 必须不小于 `mfcc_frame_length`。原始代码使用 `(B, J, W)` 扭矩张量，并通过 NumPy/SciPy 在 CPU 上计算 MFCC；本实现保留这一行为，但包装在 LeRobot batch 接口内部。

如果需要严格复现实验，建议保持：

- `observation.torque.shape[0] == observation.state.shape[0]`
- `mfcc_num_ceps: 5`
- `dim_model: 512`
