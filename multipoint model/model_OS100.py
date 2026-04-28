import os
import re
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init
import pandas as pd
import numpy as np
from PIL import Image
from torchvision import transforms
from torch.utils.data import Dataset
from torchvision import models
from torchvision.models import ResNet18_Weights
# 数据增强，0.1N无按压样本，过采样，同时对小力值加权重

class CrossAttention(nn.Module):
    """跨模态注意力机制"""
    def __init__(self, feat_dim):
        super().__init__()
        self.query = nn.Linear(feat_dim, 128)
        self.key = nn.Linear(512, 128)
        self.value = nn.Linear(512, 128)
        
    def forward(self, vision_feat, magnetic_feat):
        Q = self.query(vision_feat)
        K = self.key(magnetic_feat)
        V = self.value(magnetic_feat)
        attn = torch.softmax(Q @ K.transpose(1,2) / (Q.size(-1)**0.5), dim=-1)
        return attn @ V


class ConvFusionBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.block(x)

class MultiModalFusion(nn.Module):
    def __init__(self, max_force=5.0, output_res=56):
        super().__init__()
        self.output_res = output_res
        # 图像特征提取改为ResNet18
        resnet = models.resnet18(weights=ResNet18_Weights.DEFAULT)
        self.vision_stem = nn.Sequential(
            resnet.conv1,
            resnet.bn1,
            resnet.relu,
            resnet.maxpool
        )
        self.vision_layer1 = resnet.layer1  # [batch, 64, 56, 56]
        self.vision_layer2 = resnet.layer2  # [batch, 128, 28, 28]
        self.vision_layer3 = resnet.layer3  # [batch, 256, 14, 14]
        self.vision_layer4 = resnet.layer4  # [batch, 512, 7, 7]
        self.vision_global_pool = nn.AdaptiveAvgPool2d(1)

        # 位置分支仅使用视觉特征，保留空间结构并通过跳连恢复到56x56
        self.position_up4 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.position_fuse4 = ConvFusionBlock(256 + 256, 256)
        self.position_up3 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.position_fuse3 = ConvFusionBlock(128 + 128, 128)
        self.position_up2 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.position_fuse2 = ConvFusionBlock(64 + 64, 64)
        self.position_refine = ConvFusionBlock(64, 32)
        self.position_head = nn.Conv2d(32, 1, kernel_size=1)

        # 磁场特征提取改为Conv2d结构
        self.magnetic_net = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=2),  # [batch, 32, 1, 1]
            nn.ReLU(),
            nn.Flatten(),                     # [batch, 32]
            nn.Linear(32, 128),
            nn.ReLU(),
            nn.Linear(128, 512),
            nn.ReLU()
        )
        self.cross_attn = CrossAttention(feat_dim=512)  # vision_feat 现在是 512

        # 用于处理融合后特征的共享塔（仅服务于总力预测）
        self.shared_tower = nn.Sequential(
            nn.Linear(512 + 512 + 128, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.5) # 增加Dropout层
        )

        # 任务专属的塔结构
        self.force_tower = nn.Sequential(
            nn.Linear(512, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.5) # 增加Dropout层
        )

        self.force_head = nn.Sequential(
            nn.Linear(128, 1),
            nn.ReLU()  # 预测 log(1+force)，所以必须是非负数
        )
        
        # 接触检测分支：判定是否有按压
        self.contact_head = nn.Sequential(
            nn.Linear(512, 1)  # 二分类（输出logit，经过BCEWithLogitsLoss）
        )
        
        self._initialize_weights()
        # 关键：将位置头的bias初始化为负值，使isigmoid初始输出≈0.01
        # 参照RetinaNet，解决极端正负不平衡的初始化问题
        prior_prob = 0.01
        bias_value = -math.log((1 - prior_prob) / prior_prob)  # ≈ -4.595
        nn.init.constant_(self.position_head.bias, bias_value)
        
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d) or isinstance(m, nn.Conv1d) or isinstance(m, nn.ConvTranspose2d):
                init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                init.xavier_normal_(m.weight)
                init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                init.constant_(m.weight, 1)
                init.constant_(m.bias, 0)
                
    def forward(self, image, magnetic):
        """
        前向传播函数。

        Args:
            image (torch.Tensor): 图像张量。
            magnetic (torch.Tensor): 归一化后的磁场数据张量。

        Returns:
            tuple: 模型输出的位置概率分布和力值。
        """
        vision_x = self.vision_stem(image)
        vision_l1 = self.vision_layer1(vision_x)
        vision_l2 = self.vision_layer2(vision_l1)
        vision_l3 = self.vision_layer3(vision_l2)
        vision_l4 = self.vision_layer4(vision_l3)
        vision_feat = self.vision_global_pool(vision_l4).flatten(1)  # [batch, 512]

        # 位置分支：完全卷积化，直接输出56x56 logits
        pos_x = self.position_up4(vision_l4)
        pos_x = self.position_fuse4(torch.cat([pos_x, vision_l3], dim=1))
        pos_x = self.position_up3(pos_x)
        pos_x = self.position_fuse3(torch.cat([pos_x, vision_l2], dim=1))
        pos_x = self.position_up2(pos_x)
        pos_x = self.position_fuse2(torch.cat([pos_x, vision_l1], dim=1))
        pos_x = self.position_refine(pos_x)
        position_logit = self.position_head(pos_x).squeeze(1)

        if position_logit.shape[-1] != self.output_res:
            position_logit = F.interpolate(
                position_logit.unsqueeze(1),
                size=(self.output_res, self.output_res),
                mode='bilinear',
                align_corners=False
            ).squeeze(1)

        if magnetic.dim() == 2:
            # magnetic: [batch, 12] -> [batch, 3, 2, 2]
            magnetic_reshaped = magnetic.view(-1, 3, 2, 2)
        else:
            # 兼容性处理
            magnetic_reshaped = magnetic
        
        magnetic_feat = self.magnetic_net(magnetic_reshaped)   # [batch, 512]

        attn_feat = self.cross_attn(
            vision_feat.unsqueeze(1),
            magnetic_feat.unsqueeze(1)
        ).squeeze(1)  # [batch, 128]
        
        fused = torch.cat([vision_feat, magnetic_feat, attn_feat], dim=1)  # [batch, 1152]
        
        # 总力分支：保留视觉全局特征与磁场融合
        shared_features = self.shared_tower(fused)
        force_features = self.force_tower(shared_features)

        force_log = self.force_head(force_features) # 这里预测的是 log(1+force)
        
        # 接触头：根据共享特征预测按压概率
        contact_logit = self.contact_head(shared_features)
        
        return position_logit, force_log, contact_logit

class MultiTaskLoss(nn.Module):
    def __init__(self, pos_weight, force_weight, contact_weight=1.0, edge_weight=None, edge_width=None, output_res=None,
                 focal_alpha=0.75, focal_gamma=2.0):
        super().__init__()
        self.pos_weight = pos_weight
        self.force_weight = force_weight
        self.contact_weight = contact_weight
        self.output_res = output_res if output_res is not None else 56
        self.focal_alpha = focal_alpha  # Focal Loss 正类权重
        self.focal_gamma = focal_gamma  # Focal Loss 聚焦参数

    def forward(self, position_logit, force_log_pred, contact_logit, target_map, target_force):
        # 1. 动态清洗标签：将0.15N以下的空载样本强制认定为无按压
        # 即使数据集里包含“伪0.1N”的点，我们在计算 Loss 前强制把它清理干净
        is_contact = (target_force.view(-1) > 0.15)
        target_contact = is_contact.float().unsqueeze(1)
        
        # 克隆出要清洗的 target_map 和 target_force
        clean_target_map = target_map.clone()
        clean_target_map[~is_contact] = 0.0
        
        clean_target_force = target_force.clone()
        clean_target_force[~is_contact] = 0.0

        # 上采样 clean_target_map 到输出分辨率
        if clean_target_map.size(-1) != self.output_res:
            clean_target_map = F.interpolate(
                clean_target_map.unsqueeze(1), 
                size=(self.output_res, self.output_res), 
                mode='bilinear', 
                align_corners=False
            ).squeeze(1)
        
        # 位置损失：Focal Loss（解决极端正负不平衡，支持多点）
        target_max = clean_target_map.view(clean_target_map.size(0), -1).max(dim=1)[0].view(-1, 1, 1)
        target_normalized = clean_target_map / (target_max + 1e-8)
        position_flat = position_logit.view(position_logit.size(0), -1)
        target_flat = target_normalized.view(target_normalized.size(0), -1)
        
        # Focal Loss: 自动降低对简单背景像素的损失贡献，聚焦于困难样本
        bce = F.binary_cross_entropy_with_logits(position_flat, target_flat, reduction='none')
        p = torch.sigmoid(position_flat)
        p_t = p * target_flat + (1 - p) * (1 - target_flat)
        focal_weight = (1 - p_t) ** self.focal_gamma
        alpha_t = self.focal_alpha * target_flat + (1 - self.focal_alpha) * (1 - target_flat)
        pos_loss = (alpha_t * focal_weight * bce).mean()
        
        # 力损失：L1损失（对数空间）
        target_force_log = torch.log1p(clean_target_force)
        force_log_pred_flat = force_log_pred.view(-1)
        instance_loss = torch.abs(force_log_pred_flat - target_force_log.view(-1))
        
        c = 0.5
        weights = 1.0 / (clean_target_force.view(-1) + c)
        if weights.sum() > 0:
            weights = weights / weights.sum() * len(clean_target_force)
        
        force_loss = (instance_loss * weights).mean()
        
        # 接触损失：BCEWithLogitsLoss
        # 配合100倍的数据集过采样，设置惩罚权重为3.0，强迫网络学习空载和0.5N那细微的区别
        contact_weight = torch.where(target_contact == 0, 
                                     torch.tensor(3.0, device=target_contact.device), 
                                     torch.tensor(1.0, device=target_contact.device))
        contact_loss = F.binary_cross_entropy_with_logits(contact_logit, target_contact, weight=contact_weight)
        
        total_loss = self.pos_weight * pos_loss + self.force_weight * force_loss + self.contact_weight * contact_loss
        return total_loss, pos_loss, force_loss, contact_loss

class PressureDataset(Dataset):
    def __init__(self, root_dir, is_train=True, magnetic_mean=None, magnetic_std=None, verbose=True, output_res=56, gaussian_sigma=3.0):
        """
        初始化压力数据集。

        Args:
            root_dir (str): 数据集的根目录。
            is_train (bool): 指示是否为训练集，用于控制数据增强等。
            magnetic_mean (np.ndarray or None): 外部传入的磁场均值。
            magnetic_std (np.ndarray or None): 外部传入的磁场标准差。
            verbose (bool): 控制是否打印加载过程中的信息。
            output_res (int): 模型输出热力图的分辨率.
            gaussian_sigma (float): 生成高斯热力图标签时使用的sigma值.
        """
        self.root_dir = root_dir  # 数据集根目录
        self.is_train = is_train  # 是否为训练集
        self.verbose = verbose
        self.samples = []  # 样本列表, 将存储 (img_path, data_index)
        self.all_labels = [] # 存储所有标签
        self.all_magnetic_data = [] # 存储所有磁场数据
        self.output_res = output_res
        self.gaussian_sigma = gaussian_sigma
        self.label_shape = (output_res, output_res)  # 标签形状，与模型输出维度一致
        self.max_force = 5.0  # 最大力值，用于归一化
        self.grid_size = 14  # 原始网格大小
        
        # 加载数据
        for folder in os.listdir(root_dir):
            # 支持多点格式：(2,2)(2,3)(3,2)(3,3)-2N
            # 匹配如：(2,2)(2,3)(3,2)(3,3)-2N 或 (-3,4)-1.0N
            if re.match(r'(\(\-?\d+,\-?\d+\))+-(\d+(\.\d+)?)(-(\d+(\.\d+)?))?N', folder):
                folder_path = os.path.join(root_dir, folder)
                
                # 加载磁场数据
                # 根据数据集类型选择对应的文件名
                if 'train' in root_dir:
                    csv_name = 'processed_magnetic_data_train.csv'
                elif 'validation' in root_dir:
                    csv_name = 'processed_magnetic_data_val.csv'
                else:  # test
                    csv_name = 'processed_magnetic_data_test.csv'
                df = pd.read_csv(os.path.join(folder_path, csv_name))
                sensor_cols = [c for c in df.columns if c not in ['Index','Timestamp']]
                mag_data = df[sensor_cols].values.astype(np.float32)
                
                # 滑动窗口大小
                window_size = 5
                
                # 获取该文件夹下所有图片文件名
                img_folder = os.path.join(folder_path, 'cropped') # 图片文件夹路径*************
                # 新命名规则下，直接筛选所有jpg图片，并按文件名排序
                img_files = sorted([f for f in os.listdir(img_folder) if f.endswith('.jpg')])
                # 读取Index列用于图片匹配
                index_list = df['Index'].tolist() if 'Index' in df.columns else list(range(len(img_files)))
                # 构建图片名到文件名的映射（假设图片名包含Index前四位数字）
                img_map = {}
                for img_file in img_files:
                    # 提取图片名中的前四位数字作为Index
                    idx_str = ''.join([c for c in img_file if c.isdigit()])
                    if len(idx_str) >= 4:
                        idx = int(idx_str[:4])
                        img_map[idx] = img_file
                # 按Index顺序匹配图片
                matched_imgs = []
                for idx in index_list:
                    if idx in img_map:
                        matched_imgs.append(img_map[idx])

                # 只取一半数据
                # num_imgs_to_take = len(matched_imgs) // 2
                # matched_imgs = matched_imgs[:num_imgs_to_take]

                # 读取labels.csv作为标签
                label_csv_path = os.path.join(folder_path, 'labels.csv')
                if os.path.exists(label_csv_path):
                    import csv
                    with open(label_csv_path, 'r') as f:
                        reader = csv.reader(f)
                        rows = list(reader)
                        # 跳过首行首列
                        label_14x14 = np.array([list(map(float, row[1:])) for row in rows[1:]], dtype=np.float32)
                        
                        # 若不是14x14则补零或resize
                        if label_14x14.shape != (14, 14):
                            pad = np.zeros((14, 14), dtype=np.float32)
                            h, w = label_14x14.shape
                            pad[:h, :w] = label_14x14
                            label_14x14 = pad

                        # 将14x14的稀疏力值标签转换为56x56的高斯热力图
                        heatmap = self._generate_gaussian_heatmap(label_14x14)
                        label = heatmap
                else:
                    # 若无labels.csv则跳过
                    continue
                for i, img_file in enumerate(matched_imgs):
                    if i < len(mag_data) - window_size + 1:  # 确保有足够的磁场数据
                        current_mag_data = mag_data[i:i+window_size].mean(0)
                        self.all_magnetic_data.append(current_mag_data)
                        self.all_labels.append(label)
                        img_path = os.path.join(img_folder, img_file)
                        # 存储图像路径和数据索引
                        self.samples.append((img_path, len(self.all_labels) - 1))
        
        # 整合和归一化处理***
        self.all_labels = np.array(self.all_labels, dtype=np.float32).reshape(-1, self.output_res, self.output_res)
        self.all_magnetic_data = np.array(self.all_magnetic_data)
        
        # ====== 核心修复：在加载后立刻将“伪0.1N”空载样本强行修正为全零 0N ======
        total_force_per_sample = np.sum(self.all_labels, axis=(1, 2))
        
        # 使用原来的0.09~0.11区间寻找空载样本并进行过采样（恢复旧版）
        no_pressure_indices = np.where((total_force_per_sample > 0.09) & (total_force_per_sample < 0.11))[0]

        if self.is_train:
            if len(no_pressure_indices) > 0:
                # 找到指向这些0N数据的样本
                no_pressure_samples_to_duplicate = [
                    sample for sample in self.samples if sample[1] in no_pressure_indices
                ]

                # 恢复原来的2倍过采样因子
                oversample_factor = 100 # 极度不平衡，加强为空载(0N)样本的采样到100倍！
                if len(no_pressure_samples_to_duplicate) > 0:
                    num_original_no_pressure = len(no_pressure_samples_to_duplicate)
                    num_to_add = num_original_no_pressure * (oversample_factor - 1)

                    if self.verbose:
                        print(f"为训练集增加 {num_to_add} 个无按压样本...")
                        print(f"  - 原始无按压样本数: {num_original_no_pressure}")
                        print(f"  - 过采样因子: {oversample_factor}x")

                    # 复制样本引用并添加到总样本列表中
                    self.samples.extend(no_pressure_samples_to_duplicate * (oversample_factor - 1))

                    if self.verbose:
                        print(f"  - 训练集总样本数从 {len(self.samples) - num_to_add} 增加到 {len(self.samples)}")
        
        # print('参与归一化的磁场数据数量:', len(self.all_magnetic_data))
        # self.all_magnetic_data_raw = self.all_magnetic_data.copy() # 不再需要单独的原始数据副本
        if len(self.all_magnetic_data) > 0:
            # 使用外部归一化参数
            if magnetic_mean is not None and magnetic_std is not None:
                if self.verbose:
                    print('使用训练集归一化参数')
                self.magnetic_mean = np.array(magnetic_mean)
                self.magnetic_std = np.array(magnetic_std)
            else:
                if self.verbose:
                    print('使用自身归一化参数')
                self.magnetic_mean = np.mean(self.all_magnetic_data, axis=0)
                self.magnetic_std = np.std(self.all_magnetic_data, axis=0)
            # 此处不再对self.all_magnetic_data进行预归一化
        else:
            # 处理没有数据的情况，避免NaN
            if magnetic_mean is not None and magnetic_std is not None:
                self.magnetic_mean = np.array(magnetic_mean)
                self.magnetic_std = np.array(magnetic_std)
            else:
                self.magnetic_mean = np.zeros(self.all_magnetic_data.shape[1:] if self.all_magnetic_data.ndim > 1 else 1)
                self.magnetic_std = np.ones(self.all_magnetic_data.shape[1:] if self.all_magnetic_data.ndim > 1 else 1)
        
        # 为训练和验证/测试定义不同的transform
        self.val_transform = transforms.Compose([
            transforms.Resize((224,224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.445, 0.510, 0.819], std=[0.301, 0.258, 0.222]) # 用自身数据集图像均值和标准差
        ])
        self.train_transform = transforms.Compose([
            transforms.Resize((224,224)),
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.1), # 随机颜色变化
            # 空间变换（翻转/旋转）将手动同步应用
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.445, 0.510, 0.819], std=[0.301, 0.258, 0.222]) # 用自身数据集图像均值和标准差
        ])

    def __len__(self):
        return len(self.samples)

    def _generate_gaussian_heatmap(self, label_14x14):
        """将14x14的力值标签转换为高分辨率的高斯热力图"""
        heatmap = np.zeros(self.label_shape, dtype=np.float32)
        total_force = label_14x14.sum()
        if total_force == 0:
            return heatmap

        scale = self.output_res / 14.0
        
        # 预计算网格坐标
        x = np.arange(0, self.output_res)
        y = np.arange(0, self.output_res)
        xx, yy = np.meshgrid(x, y)

        # 找到有力的点
        true_points = np.argwhere(label_14x14 > 0)

        for r, c in true_points:
            force = label_14x14[r, c]
            # 计算在高分辨率网格中的中心点坐标
            center_x = c * scale + scale / 2.0 - 0.5
            center_y = r * scale + scale / 2.0 - 0.5
            
            # 核心修改：在训练时为中心点添加随机抖动，以增强数据
            if self.is_train:
                # 抖动范围是 [-scale/2, scale/2]，即在一个单元格内随机移动
                jitter_x = (np.random.rand() - 0.5) * scale
                jitter_y = (np.random.rand() - 0.5) * scale
                center_x += jitter_x 
                center_y += jitter_y

            # 计算高斯分布
            gaussian = np.exp(-((xx - center_x)**2 + (yy - center_y)**2) / (2 * self.gaussian_sigma**2))
            
            # 将该点的力值作为高斯峰的强度
            heatmap += gaussian * force

        # 归一化热力图，确保总能量（总力值）守恒
        if heatmap.sum() > 0:
            heatmap = heatmap / heatmap.sum() * total_force 

        return heatmap
    
    def __getitem__(self, idx):
        img_info, data_idx = self.samples[idx]
        # 使用.copy()确保对标签和磁场数据的修改不会影响原始数据集
        label = self.all_labels[data_idx].copy() # label现在是56x56的热力图
        # self.all_magnetic_data现在存储的是原始数据
        magnetic_data_raw = self.all_magnetic_data[data_idx].copy()

        # 增加一致性断言
        assert label.shape == self.label_shape, f"标签shape错误: {label.shape}"
        assert magnetic_data_raw.shape[0] == 12, f"磁场数据shape错误: {magnetic_data_raw.shape}"

        # 原始样本处理
        img_path = img_info
        try:
            img = Image.open(img_path).convert('RGB')
        except Exception as e:
            print(f"图片读取失败: {img_path}, 错误: {e}")
            # 返回一个全零张量或抛出异常
            img = Image.new('RGB', (self.output_res, self.output_res), (0, 0, 0))
        
        # 根据是否为训练集应用不同的数据处理/增强
        if self.is_train:
            # 0. 随机平移图像（模拟弹性层安装偏移，不动标签/磁场）
            #    700x700原图上偏移±5像素，对应弹性层~2-3mm
            # max_shift_px = 5  # 原图像素
            # shift_x = np.random.randint(-max_shift_px, max_shift_px + 1)
            # shift_y = np.random.randint(-max_shift_px, max_shift_px + 1)
            # if shift_x != 0 or shift_y != 0:
            #     from PIL import ImageChops
            #     # 平移后边缘用边缘像素填充
            #     img = ImageChops.offset(img, shift_x, shift_y)
            #     w, h = img.size
            #     # 填充边缘（offset会wrap，需要用边缘像素覆盖wrap区域）
            #     img_np = np.array(img)
            #     if shift_x > 0:
            #         img_np[:, :shift_x] = img_np[:, shift_x:shift_x+1]
            #     elif shift_x < 0:
            #         img_np[:, shift_x:] = img_np[:, shift_x-1:shift_x]
            #     if shift_y > 0:
            #         img_np[:shift_y, :] = img_np[shift_y:shift_y+1, :]
            #     elif shift_y < 0:
            #         img_np[shift_y:, :] = img_np[shift_y-1:shift_y, :]
            #     img = Image.fromarray(img_np)

            # 同步的空间数据增强 (对原始磁场数据操作)
            # 1. 随机水平翻转
            if np.random.rand() > 0.5:
                img = img.transpose(Image.FLIP_LEFT_RIGHT)
                label = np.fliplr(label).copy()
                # 交换 S1(左下) <-> S3(右下) 和 S2(左上) <-> S4(右上)
                s1, s2, s3, s4 = magnetic_data_raw[0:3].copy(), magnetic_data_raw[3:6].copy(), magnetic_data_raw[6:9].copy(), magnetic_data_raw[9:12].copy()
                magnetic_data_raw[0:3], magnetic_data_raw[3:6], magnetic_data_raw[6:9], magnetic_data_raw[9:12] = s3, s4, s1, s2
                # x分量反号
                for i in [0, 3, 6, 9]:
                    magnetic_data_raw[i] *= -1

            # 2. 随机垂直翻转
            if np.random.rand() > 0.5:
                img = img.transpose(Image.FLIP_TOP_BOTTOM)
                label = np.flipud(label).copy()
                # 交换 S1(左下) <-> S2(左上) 和 S3(右下) <-> S4(右上)
                s1, s2, s3, s4 = magnetic_data_raw[0:3].copy(), magnetic_data_raw[3:6].copy(), magnetic_data_raw[6:9].copy(), magnetic_data_raw[9:12].copy()
                magnetic_data_raw[0:3], magnetic_data_raw[3:6], magnetic_data_raw[6:9], magnetic_data_raw[9:12] = s2, s1, s4, s3
                # y分量反号
                for i in [1, 4, 7, 10]:
                    magnetic_data_raw[i] *= -1

            # 图像的非空间变换
            img_tensor = self.train_transform(img)

            # 在原始磁场数据上添加噪声
            noise = np.random.normal(0, 0.1, magnetic_data_raw.shape).astype(np.float32)
            magnetic_data_raw += noise
        else:
            img_tensor = self.val_transform(img)
        
        # 归一化和张量转换
        # `magnetic_data_raw` 此时可能已经过翻转和加噪
        magnetic_normalized = (magnetic_data_raw - self.magnetic_mean) / (self.magnetic_std + 1e-8)
        
        label_tensor = torch.tensor(label, dtype=torch.float32)
        magnetic_tensor = torch.tensor(magnetic_normalized, dtype=torch.float32)
        return img_tensor, magnetic_tensor, label_tensor


