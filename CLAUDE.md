# CLAUDE.md

本文件为 Claude Code (claude.ai/code) 在此仓库中工作时提供指引。

## 项目概述

基于多模态融合（视觉 + 磁场）的触觉传感器研究。模型从摄像头图像和 12 轴磁场数据（4 个传感器 × 3 轴）预测压力分布（位置 + 力）。

## 关键文件

| 文件 | 用途 |
|------|------|
| `model_BCE.py` | 核心模型 + 数据集：`MultiModalFusion`、`MultiTaskLoss`、`PressureDataset` |
| `train_200_OS2_WIT_HD.py` | 训练循环，包含早停、断点续训、余弦退火 |
| `test_HD.py` | 评估，生成论文级可视化（R²、Bland-Altman、ECDF、Hit@r） |
| `predict_realtime_HD.py` | 实时推理系统，集成摄像头 + 串口 + OpenGL 3D 渲染 |

## 模型架构

- **视觉**：ResNet18 骨干网络（预训练），从 layer1-layer4 提取多尺度特征
- **磁场编码器**：Conv2d(3→32) → FC → 512 维特征
- **交叉注意力**：视觉特征 (512) 作为 query 查询磁场特征 (512)
- **位置解码器**：ConvTranspose2d 跳跃连接，通过 sigmoid 输出 56×56 logits
- **力值头**：共享塔 → 力值塔 → ReLU（预测 log(1+force)）
- **损失函数**：Focal Loss（位置）+ 对数空间加权 L1（力值）

## 数据集

- 样本按距离组织：`dataset/train_4mm`、`train_8mm`、`train_12mm`、`validation_*`、`test_*`
- 每个样本：裁剪图像 (700×700) + 12 轴磁场读数 + 14×14 压力标签
- 标签转换为 56×56 高斯热力图（`gaussian_sigma=3.0`）
- 图像归一化：mean=[0.445, 0.510, 0.819], std=[0.301, 0.258, 0.222]
- 磁场归一化：z-score，全局均值和标准差在整个训练集上计算
- 数据增强：随机平移、水平/垂直翻转（带磁场通道交换）、色彩抖动、高斯噪声

## 常用命令

```bash
# 从头训练
python train_200_OS2_WIT_HD.py

# 从断点恢复训练 —— 在 train_200_OS2_WIT_HD.py 中取消注释 checkpoint_path 行

# 评估
python test_HD.py

# 运行实时预测（需要摄像头 + 串口硬件）
python predict_realtime_HD.py

# 切换模型变体 —— 修改 test_HD.py 中的 model_name 变量：
# 支持：'model_200_OS2_WIT_HD'（单模型模块）、model_BCE（默认）
```

## 配置模式

- **文件名前缀**（脚本中的 `filename`）：控制使用哪个 `.pth` 和 `.npy` 文件
  - `ResNet18_200_OS2_WIT_HD_BCE` — 当前活跃模型
- **输出分辨率**：`OUTPUT_RES = 56`（56×56 热力图），与模型和数据集中的 `output_res` 保持一致
- **归一化参数**：保存为 `{filename}.npy`，包含 `magnetic_mean` 和 `magnetic_std`
- **检查点**：保存到 `Backup/Datasave/`，包含完整的优化器/调度器状态以支持断点续训
- **测试结果**：保存到 `test_results/`，按时间戳创建子目录，包含 .png 图像和 .npy 数据

## 关键训练参数

- 优化器：AdamW（lr=4e-3, weight_decay=1e-4）
- 调度器：CosineAnnealingLR（T_max=200）
- 早停：验证损失连续 20 轮无改善时停止
- 梯度裁剪：max_norm=1.0
- 批次大小：256，工作线程数：8
- 混合精度：关闭（float32）
- 训练轮数：200

## 硬件依赖（实时模式）

- 摄像头："DICOTA 4K"（可通过 `self.camera_name` 配置）
- 串口：COM3 @ 1Mbps（12 轴磁场数据）
- 姿态校准：`pose_calibration_data_3.npz`（基于 PCA 的磁场漂移补偿）
