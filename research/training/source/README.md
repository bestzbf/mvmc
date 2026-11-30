# MultiCamera4RC 研究训练

[项目代码导航](../../../docs/project-guide.md) · [数据与 GT](../../../docs/training-data.md) · [部署与续训](../README.md) · [研究权重推理](../../../docs/research-inference.md) · [基准评估](../../evaluation/README.md)

这里是 mvmc 的研究代码。Python 包为 `multicamera4rc`，包含训练、GT 加载、研究模型和配套推理。它和顶层公开推理包分别安装。冻结评估也有一套独立的 `multicamera4rc`，两套研究源码不要导入同一个进程。

## 安装与 CPU 验证

从本仓库根目录执行。真实训练需要相应数据、匹配的初始化权重或完整断点，以及可用的训练 GPU。

```bash
python -m venv .venv-research
source .venv-research/bin/activate
python -m pip install -e './research/training/source[data,test,weights]'

python -m multicamera4rc --help
python -m multicamera4rc demo --output outputs/research_smoke --train-steps 2
python -m multicamera4rc adapter-demo --output outputs/research_adapter_smoke --train-steps 2
(cd research/training/source && python -m pytest -q)
```

`demo` 使用生成样本跑小模型训练和推理；`adapter-demo` 另验证原生 HDF5 适配器。两者检查执行路径，不用于衡量模型精度。部署级准入、分布式和断点回归见[训练测试指南](../tests/activation/README.md)。

Ego-Exo4D 配方设置 `include_aria: true` 时加装 `aria` 扩展，运行 `python -m pip install -e './research/training/source[data,aria]'`。Syn4D 使用 `data` 扩展中的 OpenEXR 读取深度。训练环境应能同时导入 OpenEXR 和 OpenCV。

## 配置与启动

[原生 Kubric 配置](multicamera4rc/configs/kubric_multicam_native.yaml)和[混合配置示例](multicamera4rc/configs/mixed_native.yaml)用来说明字段。将数据配置复制到自己的运行目录并替换机器路径，核对 split、场景清单、每源相机／时间布局与 `dense_kind`。混合不同时间长度或不同稠密标签配方时，使用每卡 batch 1，按需要设置 `--gradient-accumulation`。

```bash
# 新实验：选择已确认空闲的 GPU 和新输出目录。
python -m multicamera4rc launch \
  --gpus 0 --preset giant --batch-size 1 --workers 2 \
  --data-config /path/to/train_data.yaml --pretrained /path/to/4RC/model.safetensors \
  --decoder-memory target_time --output /path/to/new_training_run \
  --steps 1000 --save-every 100
```

| 任务 | 参数 | 状态 |
| --- | --- | --- |
| 从原始 4RC 初始化 | `--pretrained` | 加载 4RC 参数，新建训练状态 |
| 从研究权重创建独立实验 | `--initialize-native` | 读取模型配置和参数，新建优化器、随机数状态和采样游标 |
| 原样续训 | `--resume` | 恢复模型、Adam、学习率计划、随机数状态、采样游标和本版保存的训练阶段 |
| 修改原生采样配方后续训 | `--resume --migrate-data-config` | 保留模型、Adam 和学习率计划，显式从新数据流起点采样 |

`--steps` 表示累计目标步数。`--lr-end-step` 定义学习率计划终点。延长 `--steps` 会继续使用断点中已有的学习率计划。开启新阶段时，显式指定学习率计划和需要覆盖的组学习率。直接训练支持 `--manifest`。新保存的断点记录清单哈希，变更后用 `--reset-data-cursor` 确认从新数据流起点训练。

新实验选择独立的 `--output`。同目录续训从最新的完整检查点继续。保存的模型配置决定 decoder K/V、时间原点与 refiner。普通 `--resume` 会继承源观察数、Q×T 预算、每卡批量、梯度累积步数和训练精度。旧断点缺少相应元数据时，批量与累积各默认 1，训练精度默认为 FP32。显式传入 `--batch-size`、`--gradient-accumulation` 或 `--amp` / `--no-amp` 可调整这些选项。要复现连续训练，请使用相同的卡数和数据配方。`--steps` 表示目标总步数。损失配方用 `--loss-config` 归档。

`launch --dry-run` 查询 NVIDIA 设备并打印物理卡到 rank 的映射和实际命令。需要为生产续训绑定共享资源时，按[部署指南](../README.md)配置运行环境和准入验证。

### 消融与分阶段实验

`launch` 和 `train` 都支持 `--initialize-native`、`--ablation`、`--motion-only`、`--geometry-only`。选定阶段后普通 `--resume` 自动恢复该阶段冻结的参数。切换阶段时从父权重另起训练。结构选项如 `--refinement-version v2` 和 `--depth-refiner bilateral` 使用独立初始化，按需开启 `--allow-partial-native-init`。跨时刻相对位姿、点梯度和 patch matching 由各自的损失配置控制，采用同场景对照判断效果。

## 固定验证

`evaluate` 用于带渲染器 GT 的 Kubric、MV-Kubric 或 Syn4D。多源训练可单独提供一份固定 C×T 布局的留出配置。训练和验证的场景需物理隔离，验证读取固定相机与时间并使用原始图像外观。

```bash
python -m multicamera4rc evaluate \
  --data-config /path/to/train_data.yaml \
  --validation-config /path/to/heldout_renderer.yaml \
  --checkpoints "ours=/path/to/checkpoint.pt" \
  --plan /path/to/frozen_val_plan.json \
  --output /path/to/new_validation --device cuda
```

新计划生成后，后续权重复用同一计划。正式基准的输入、权重和评分口径见[基准评估入口](../../evaluation/README.md)。

## 代码分工和监督

| 要查什么 | 从这些文件开始 |
|---|---|
| 启动、单步逻辑、参数组 | [launch.py](multicamera4rc/launch.py)、[train.py](multicamera4rc/train.py)、[optim.py](multicamera4rc/optim.py)、[schedule.py](multicamera4rc/schedule.py) |
| 数据如何选入 | [mixture.py](multicamera4rc/datasets/mixture.py)、[registry.py](multicamera4rc/datasets/registry.py)、[adapters/](multicamera4rc/datasets/adapters) |
| RGB、标定和标签如何对齐 | [bridge.py](multicamera4rc/datasets/bridge.py)、[augmentation.py](multicamera4rc/datasets/augmentation.py) |
| 2D 轨迹的起点、终点和有效掩码 | [image_tracks.py](multicamera4rc/datasets/image_tracks.py)、[Panoptic 轨迹适配器](multicamera4rc/datasets/adapters/panoptic_tracks.py)、[端点回归测试](tests/multicamera4rc/test_image_track_endpoints.py) |
| 3D 运动投影到标注像素的损失和梯度 | [reprojection.py](multicamera4rc/reprojection.py)、[重投影回归测试](tests/multicamera4rc/test_image_track_reprojection.py) |
| 哪些标签进入 loss | [dense.py](multicamera4rc/datasets/dense.py)、[partial_dense.py](multicamera4rc/datasets/partial_dense.py)、[camera_only.py](multicamera4rc/datasets/camera_only.py)、[kinoptic_human.py](multicamera4rc/datasets/kinoptic_human.py)、[losses.py](multicamera4rc/losses.py) |
| 模型、可见性和 refiner | [model.py](multicamera4rc/model.py)、[motion.py](multicamera4rc/motion.py)、[refinement.py](multicamera4rc/refinement.py)、[visibility.py](multicamera4rc/visibility.py) |
| 保存、恢复和推理 | [checkpoint.py](multicamera4rc/checkpoint.py)、[prepare_inference.py](multicamera4rc/prepare_inference.py)、[infer.py](multicamera4rc/infer.py)、[export.py](multicamera4rc/export.py) |

调试某个数据源时依次检查原始标注、适配器输出及最终有效掩码。几何配方只监督有深度的同一时刻起点；未知的跨帧运动不填成静止。轨迹、位移、相机、可见性和人体关节分别有有效性条件。Stereo4D 提供稀疏伪轨迹，Kinoptic 实测深度、官方关节位移和表面伪位移分别装配。实际启用的数据和权重以绑定的生产配置为准。文档里的历史 GT 资格和训练状态不代替活跃日志。

模型以 RGB、相机 ID 和共享整数帧号为输入；GT 相机与深度是监督。公开接口、研究模型和冻结 checkpoint 的关系见[版本与网络结构](../../../docs/training-architecture.md)。

## 来源与许可

沿用上游 4RC 的部分模块和参数命名。第三方模块、修改和许可见 [NOTICE](multicamera4rc/vendor/NOTICE)、[来源表](multicamera4rc/vendor/UPSTREAM.json)、[S-Lab 许可](multicamera4rc/vendor/LICENSE.S-Lab)和 [Apache-2.0](multicamera4rc/vendor/LICENSE.Apache-2.0)。
