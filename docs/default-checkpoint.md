# 魔搭默认权重：195500

[项目导航](project-guide.md) · [魔搭模型卡](https://modelscope.cn/models/binfengzou/MultiD4RT) · [研究推理准备](research-inference.md)

魔搭仓库的 `configuration.json` 指定默认权重。**195500 含 TrajectoryRefiner**，用下文的配套运行时加载。

## 下载并准备样例

```bash
git clone https://github.com/bestzbf/mvmc.git
cd mvmc
python3 -m venv .venv
source .venv/bin/activate
python -m pip install 'modelscope>=1.35.1'
python scripts/download_default_checkpoint.py
python -m pip install -r weights/mvmc-default/runtime/requirements.txt
```

使用 Python 3.10 或更新版本。下载脚本读取魔搭的默认配置，校验权重和源码的 SHA-256，解包到 `weights/mvmc-default/runtime/`，并生成两相机、两时刻的 RGB 样例。自定义下载目录时，用 `--output` 下载，再把同一路径传给推理入口的 `--release-dir`。

## CUDA 推理

```bash
python scripts/run_default_inference.py --device cuda
```

CUDA 入口自动选择混合精度，并规避部分 PyTorch 与 cuDNN 组合无法生成注意力执行计划的问题。

## CPU 推理

```bash
python scripts/run_default_inference.py --device cpu --output outputs/default_demo_cpu
```

推理目录会生成 `inference.json` 和 `clip_000000.pt`。所有片段保存后，`inference.json` 的 `stage` 为 `complete`，`prediction_files` 列出本次输出。重跑时请用 `--output` 指定新的目录。CPU 推理加载完整 giant 权重，请预留足够的内存。用自己的图像时，准备同分辨率、共用帧号的 RGB 序列并替换 `--manifest`。保存的 K/V 与时间原点为 `target_time` 和 `clip_start`。 [RGB 清单格式](inference.md#图像与-manifest)

文件约 6.11 GB（FP32）；SHA-256 是 `2d76af9a0ded8b90f93954d1c730bd85a874e8d99bcae43149b7d2088cd4c5ea`。导出保留全部 **1148 个张量**，不包含训练状态。默认版本按 DexYCB 10、Panoptic 6、MV-Kubric 30 共 46 个完整评估场景选择；三组等权 APD **87.58%**、EPE **14.14 cm**。这不代表同一权重在每个单项均最优。
