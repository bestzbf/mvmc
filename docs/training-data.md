# 研究训练数据与 GT

[训练入口](../research/training/source/README.md) · [项目导航](project-guide.md)

最后一轮 B300 长序列实验采用 `native` 图像、`dense` 批次协议和 `balanced_coverage`。配方有 36 个训练源，同一数据集的不同眼位、相机布局或时序跨度各占一个采样源。下表描述该次运行的配方。新训练以显式传给 `--data-config` 的配置为准。

| 配方 | 训练源 | 有效监督 |
| --- | --- | --- |
| `kubric` | Kubric variable、MV-Kubric official | 标定、稠密深度、渲染器三维轨迹和可见性 |
| `syn4d` | Syn4D v1、Syn4D v1 long56、Syn4D sim | 标定、稠密深度、同一表面点的三维运动及可见性。long56 是双目各 8 帧，步幅 8，首尾相距 56 帧 |
| `replica_flow` | Dynamic Replica 左目、右目 | 标定及深度。有效相邻帧对提供位移。右目窗口经几何有效性筛选后仍无有效帧对时，只使用几何监督 |
| `vkitti_scene_flow` | Virtual KITTI 2 Camera 0、Camera 1、双目 | 标定、稠密深度和有效相邻帧场景流 |
| `geometry` | TartanAir v1 左、右、双目。TartanAir v2 前、后、左、右、上、下双目及前视单目 | 深度和标定。多视角深度重叠支持同时刻几何约束 |
| `geometry` | Hypersim、ScanNet、ScanNet++、WildRGB-D、BlendedMVS、Taskonomy、Panoptic Kinoptic geometry | 深度和标定。Kinoptic 只使用通过 RGB/深度对齐与可见性筛选的像素 |
| `geometry_tracks` | Waymo LiDAR geometry、BEHAVE sensor rigid | 有效深度、标定和预计算稀疏轨迹。Waymo 深度来自 LiDAR 投影。BEHAVE 使用通过核验的前景深度与运动点 |
| `pointodyssey_tracks` | PointOdyssey | 几何及原生稀疏轨迹。有效性与可见性分别取自标注 |
| `camera_only` | Panoptic calibration、Ego-Exo4D camera only | 内参与旋转。平移和深度有效掩码关闭 |
| `camera_joint_motion` | Ego-Exo4D camera joint motion | 有效标定和关节跨帧相对位移。关节位置不作为绝对深度或绝对轨迹目标 |
| `camera_tracks` | Stereo4D 左目、双目 | 标定和稀疏伪轨迹。通过 RGB 几何核验的右目对应进入独立的双目重投影项，该运行的权重为 0.02 |
| `kinoptic_human` | Kinoptic human motion | 有效几何、官方人体关节运动和带独立有效性与不确定度的表面伪位移 |

`dense` 表示统一的批次格式。相机、深度、稠密或稀疏位移分别检查各自的有效掩码。部分稠密配方把同一源时刻的有效反投影用作轨迹起点。未知的时序运动保留为无效标签。Stereo4D 稀疏匹配和可见性 BCE 使用独立的有效掩码。主训练的 Mono/Stereo 和时序布局由配方以及每条样本的标注决定。

## 数据进入模型的路径

1. [适配器](../research/training/source/multicamera4rc/datasets/adapters)读取 RGB、标定和原始 GT。数据清单限定场景和可用帧。 [混合采样器](../research/training/source/multicamera4rc/datasets/mixture.py)按权重和布局选择样本，并记录无效片段的重采样原因。
2. [预处理](../research/training/source/multicamera4rc/datasets/bridge.py)同步转换 RGB、深度、内参和稀疏像素坐标。`native` 保持原始比例和分辨率，在右侧、底部补到 patch14 网格。`fit` 等比缩放，`resize` 按显式高宽缩放。缩放的主点遵循 `c' = (c + 0.5) * s - 0.5`。
3. 第一个有效观察定义世界坐标系。原始轨迹、位移和 c2w 转到该参考系。 [标签装配代码](../research/training/source/multicamera4rc/datasets/dense.py)按本批选择的源观察生成标签。真实稀疏轨迹和伪轨迹保留不同的梯度策略。
4. [损失](../research/training/source/multicamera4rc/losses.py)按有效标签计算，每组损失的权重以实际运行的 `--loss-config` 和 checkpoint 为准。每步的 `rank_batches` 可查看真实抽到的源、输入画布、有效数量和右目回退情况。
