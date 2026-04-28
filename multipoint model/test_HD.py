import os
import torch
import torch.nn as nn
import numpy as np
import importlib
from torch.utils.data import DataLoader
from tqdm import tqdm
import matplotlib.pyplot as plt
import warnings
from datetime import datetime
warnings.filterwarnings("ignore", message="TypedStorage is deprecated")

# --- 模型选择 ---
# 只需修改这里的 model_name 即可切换测试模型
# 可选: 'model_vision_only', 'model_magnetic_only', 'model_advanced_fusion', 'model_multimodal'
model_name = 'model_200_OS2_WIT_HD' 
filename = 'ResNet18_200_OS2_WIT_HD_BCE' # 与模型对应的权重文件名
# --- 模型选择 ---

# 动态导入模型和数据集
try:
    module = importlib.import_module(model_name)
    MultiModalFusion = module.MultiModalFusion
    PressureDataset = module.PressureDataset
    MultiTaskLoss = module.MultiTaskLoss
except ImportError:
    print(f"错误: 无法找到或导入 '{model_name}.py'。请确保文件名正确。")
    exit()


plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.size'] = 20
plt.rcParams['axes.labelsize'] = 20
plt.rcParams['axes.titlesize'] = 20
plt.rcParams['xtick.labelsize'] = 20
plt.rcParams['ytick.labelsize'] = 20

def load_model(model_path, device, output_res=56):
    model = MultiModalFusion(output_res=output_res).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.eval()
    return model


def evaluate_model(model, test_loader, device, criterion=None, output_res=56, output_dir=None):
    """
    增强版测试评估：在原有指标基础上，增加更丰富的论文级可视化，并将所有图片保存到指定文件夹。
    """
    model.eval()
    # 统计变量
    all_pos_err = []
    all_total_force_mae = []  # 用于存储每个样本的总力值误差
    y_true_force, y_pred_force = [], []  # 散点/R2/Bland-Altman 使用
    entropy_list, entropy_poserr_pair = [], []  # 概率熵与位置误差相关性

    # 高分辨率热力图的变量（均值/计数/平方项用于标准差）
    loc_error_map = np.zeros((output_res, output_res), dtype=np.float64)
    loc_error_sqmap = np.zeros((output_res, output_res), dtype=np.float64)
    loc_error_count = np.zeros((output_res, output_res), dtype=np.float64)

    total_point_force_abs_error = np.zeros((output_res, output_res), dtype=np.float64)
    total_point_force_abs_error_sq = np.zeros((output_res, output_res), dtype=np.float64)
    point_force_count = np.zeros((output_res, output_res), dtype=np.float64)

    total_loss = 0.0
    total_samples = 0
    total_pos_loss = 0.0
    total_force_loss = 0.0

    # 创建输出文件夹
    if output_dir is None:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        output_dir = os.path.join('test_results', f'results_{timestamp}')
    os.makedirs(output_dir, exist_ok=True)

    with torch.no_grad():
        for batch in tqdm(test_loader, desc='测试中'):
            images, magnetic, labels = None, None, None

            # 根据模型类型解包数据
            if 'vision_only' in model_name:
                images, labels = batch
            elif 'magnetic_only' in model_name:
                magnetic, labels = batch
            else: # 融合模型
                images, magnetic, labels = batch

            labels = labels.to(device)
            
            # 根据模型类型选择输入并进行预测
            if 'vision_only' in model_name:
                images = images.to(device)
                position_logit, force_log_pred, contact_logit = model(images)
            elif 'magnetic_only' in model_name:
                magnetic = magnetic.to(device)
                position_logit, force_log_pred, contact_logit = model(magnetic)
            else: # 融合模型
                images = images.to(device)
                magnetic = magnetic.to(device)
                position_logit, force_log_pred, contact_logit = model(images, magnetic)
                
            # 将对数力值还原为真实力值
            force_pred = torch.expm1(force_log_pred)
            
            # --- 将logits通过Sigmoid转换为独立概率 ---
            position_pred = torch.sigmoid(position_logit).view(position_logit.size(0), output_res, output_res)

            # 统计loss（与训练尽量一致）
            if criterion is not None:
                force_labels = labels.view(labels.size(0), -1).sum(dim=1, keepdim=True).to(device)
                position_labels = labels
                loss = criterion(position_logit, force_log_pred, contact_logit, position_labels, force_labels)
                # 若 criterion 返回的是 (total, pos, force, contact) 或其他长度，做兼容处理
                if isinstance(loss, (tuple, list)):
                    total_loss += float(loss[0].item())
                else:
                    total_loss += float(loss.item())
                total_samples += labels.size(0)

                # 报告用度量：位置用归一化到[0,1]的target对比sigmoid输出
                pos_criterion = nn.MSELoss(reduction='mean')
                force_criterion = nn.L1Loss(reduction='mean')
                target_max = position_labels.view(position_labels.size(0), -1).max(dim=1)[0].view(-1, 1, 1)
                pos_labels_normalized = position_labels / (target_max + 1e-8)
                pos_loss = pos_criterion(position_pred, pos_labels_normalized)
                force_loss = force_criterion(force_pred.view(-1), force_labels.view(-1))
                total_pos_loss += pos_loss.item() * labels.size(0)
                total_force_loss += force_loss.item() * labels.size(0)

            position_pred_np = position_pred.cpu().numpy()  # (B, H, W)
            force_pred_np = force_pred.cpu().numpy().reshape(-1)  # (B,)
            labels_np = labels.cpu().numpy()  # (B, H, W)

            # 预计算坐标网格
            x = np.arange(output_res)
            y = np.arange(output_res)
            xx, yy = np.meshgrid(x, y)

            # 逐像素二值熵，用于不确定性与误差关系分析
            with torch.no_grad():
                p = position_pred.view(position_pred.size(0), -1).clamp(1e-7, 1 - 1e-7)
                H = -(p * torch.log(p) + (1 - p) * torch.log(1 - p)).sum(dim=1)
                entropy_list.extend(H.cpu().numpy().tolist())

            for b in range(labels_np.shape[0]):
                true_heatmap = labels_np[b]
                pred_heatmap_prob = position_pred_np[b]
                pred_total_force = force_pred_np[b]
                true_total_force = true_heatmap.sum()

                # 保存总力用于回归/一致性分析
                y_true_force.append(true_total_force)
                y_pred_force.append(pred_total_force)

                # --- 1. 总力值MAE ---
                all_total_force_mae.append(abs(pred_total_force - true_total_force))

                # --- 2. 位置误差（质心） ---
                if true_total_force > 1e-3:
                    true_x = np.sum(xx * true_heatmap) / true_total_force
                    true_y = np.sum(yy * true_heatmap) / true_total_force

                    # 考虑到由于Sigmoid和负Bias初始化，背景可能有~0.01的基础概率
                    # 这里必须滤除背景概率，否则背景概率的总和(约56*56*0.01=31)会远大于按压点概率(约1)，导致质心被严重拉向中心
                    threshold = pred_heatmap_prob.max() * 0.2
                    valid_mask = pred_heatmap_prob > threshold
                    
                    if valid_mask.any():
                        valid_probs = pred_heatmap_prob[valid_mask]
                        valid_x = xx[valid_mask]
                        valid_y = yy[valid_mask]
                        pred_x = np.sum(valid_x * valid_probs) / valid_probs.sum()
                        pred_y = np.sum(valid_y * valid_probs) / valid_probs.sum()
                    else:
                        pred_y, pred_x = np.unravel_index(np.argmax(pred_heatmap_prob), pred_heatmap_prob.shape)

                    pos_err = np.sqrt((true_x - pred_x) ** 2 + (true_y - pred_y) ** 2) * (56.0 / output_res)
                    all_pos_err.append(pos_err)

                    # 在真实受力区域内累积（避免背景噪声）
                    true_mask = true_heatmap > (true_heatmap.max() * 0.05)
                    loc_error_map[true_mask] += pos_err
                    loc_error_sqmap[true_mask] += (pos_err ** 2)
                    loc_error_count[true_mask] += 1

                    # 记录用于 熵-误差 相关性
                    entropy_poserr_pair.append(pos_err)

                # --- 3. 每点力值误差（在真实受力区域） ---
                pred_force_map = pred_heatmap_prob * pred_total_force / (pred_heatmap_prob.sum() + 1e-8)
                abs_point_error = np.abs(pred_force_map - true_heatmap)
                abs_point_error_sq = abs_point_error ** 2

                if 'true_mask' in locals() and true_total_force > 1e-3 and true_mask.any():
                    total_point_force_abs_error[true_mask] += abs_point_error[true_mask]
                    total_point_force_abs_error_sq[true_mask] += abs_point_error_sq[true_mask]
                    point_force_count[true_mask] += 1
                
    # 平均误差与标准差（对计数>0的格点有效）
    with np.errstate(invalid='ignore', divide='ignore'):
        avg_loc_error = np.where(loc_error_count > 0, loc_error_map / loc_error_count, np.nan)
        avg_point_force_error = np.where(point_force_count > 0, total_point_force_abs_error / point_force_count, np.nan)

        # 标准差（基于绝对误差的方差近似）：std = sqrt(E[x^2] - (E[x])^2)
        loc_error_var = np.where(loc_error_count > 0, (loc_error_sqmap / loc_error_count) - (avg_loc_error ** 2), np.nan)
        loc_error_std = np.sqrt(np.clip(loc_error_var, a_min=0, a_max=None))

        point_force_abs_var = np.where(point_force_count > 0, (total_point_force_abs_error_sq / point_force_count) - (avg_point_force_error ** 2), np.nan)
        point_force_abs_std = np.sqrt(np.clip(point_force_abs_var, a_min=0, a_max=None))

    # 聚合级别数值打印
    print(f"全体样本平均位置误差: {np.mean(all_pos_err):.2f} mm")
    print(f"全体样本平均总力误差: {np.mean(all_total_force_mae):.4f} N")
    print(f"热力图各点平均力误差: {np.nanmean(avg_point_force_error):.4f} N")

    if total_samples > 0:
        print(f"测试集总loss: {total_loss / len(test_loader):.6f}")
        print(f"位置loss均值: {total_pos_loss / total_samples:.6f}")
        print(f"力loss均值: {total_force_loss / total_samples:.6f}")

    # ============= 论文级可视化 =============
    from matplotlib.colors import LinearSegmentedColormap
    colors = [(1, 1, 1), (1, 0.647, 0), (1, 0.27, 0)]
    cmap = LinearSegmentedColormap.from_list('white_orangered', colors, N=256)
    viridis = plt.get_cmap('viridis')

    # 1) 位置误差分布直方图（原有）
    plt.figure(figsize=(8, 6))
    plt.hist(all_pos_err, bins=30, edgecolor='k')
    plt.title('Localization Error Distribution (mm)')
    plt.xlabel('Localization Error (mm)')
    plt.ylabel('Frequency')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'test_loc_error_distribution.png'), dpi=500)

    # 2) 位置误差热力图（均值，原有）
    plt.figure(figsize=(8, 6))
    im = plt.imshow(avg_loc_error, cmap=cmap, origin='upper', vmin=0, vmax=np.nanmax(avg_loc_error))
    plt.colorbar(im, label='Mean Localization Error (mm)')
    plt.title(f'{output_res}x{output_res} Grid Mean Localization Error Heatmap')
    plt.xlabel('Column Index')
    plt.ylabel('Row Index')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'test_loc_error_heatmap_mean.png'), dpi=500)

    # 3) 力值误差热力图（均值，原有）
    plt.figure(figsize=(8, 6))
    im = plt.imshow(avg_point_force_error, cmap=cmap, origin='upper', vmin=0, vmax=np.nanmax(avg_point_force_error))
    plt.colorbar(im, label='Mean Point-wise Force Error (N)')
    plt.title(f'{output_res}x{output_res} Grid Mean Point-wise Force Error Heatmap')
    plt.xlabel('Column Index')
    plt.ylabel('Row Index')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'test_force_error_heatmap_mean.png'), dpi=500)

    # 4) 位置误差标准差热力图（新）
    plt.figure(figsize=(8, 6))
    im = plt.imshow(loc_error_std, cmap=viridis, origin='upper')
    plt.colorbar(im, label='Std of Localization Error (mm)')
    plt.title(f'{output_res}x{output_res} Grid Std of Localization Error')
    plt.xlabel('Column Index')
    plt.ylabel('Row Index')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'test_loc_error_heatmap_std.png'), dpi=500)

    # 5) 力值绝对误差标准差热力图（新）
    plt.figure(figsize=(8, 6))
    im = plt.imshow(point_force_abs_std, cmap=viridis, origin='upper')
    plt.colorbar(im, label='Std of Absolute Point-wise Force Error (N)')
    plt.title(f'{output_res}x{output_res} Grid Std of Abs Point-wise Force Error')
    plt.xlabel('Column Index')
    plt.ylabel('Row Index')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'test_force_error_heatmap_std.png'), dpi=500)

    # 6) 受力覆盖计数热力图（新，对数刻度）
    plt.figure(figsize=(8, 6))
    log_counts = np.log10(point_force_count + 1)
    im = plt.imshow(log_counts, cmap=viridis, origin='upper')
    plt.colorbar(im, label='log10(Count + 1)')
    plt.title(f'{output_res}x{output_res} Grid Coverage Count (log-scale)')
    plt.xlabel('Column Index')
    plt.ylabel('Row Index')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'test_coverage_heatmap_logcount.png'), dpi=500)

    # 7) 总力 预测 vs 真实 散点 + 回归线 + R^2（新）
    y_true = np.array(y_true_force)
    y_pred = np.array(y_pred_force)
    plt.figure(figsize=(6.5, 6))
    plt.scatter(y_true, y_pred, s=12, alpha=0.4, edgecolors='none')
    # y=x 参考线
    lims = [min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())]
    plt.plot(lims, lims, 'k--', lw=1, label='y = x')
    # 最小二乘回归
    if y_true.size > 1:
        k, b = np.polyfit(y_true, y_pred, 1)
        xx = np.linspace(lims[0], lims[1], 100)
        plt.plot(xx, k * xx + b, 'r-', lw=1.5, label=f'y = {k:.3f}x + {b:.3f}')
        r2 = np.corrcoef(y_true, y_pred)[0, 1] ** 2
        plt.text(0.02, 0.98, f'R$^2$ = {r2:.4f}', transform=plt.gca().transAxes, va='top')
    plt.xlabel('True Total Force (N)')
    plt.ylabel('Predicted Total Force (N)')
    plt.title('Total Force: Prediction vs Ground Truth')
    plt.legend(loc='lower right')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'scatter_total_force_regression.png'), dpi=500)

    # 8) Bland–Altman 一致性图（新）
    if y_true.size > 1:
        mean_val = (y_true + y_pred) / 2
        diff = y_pred - y_true
        md = np.mean(diff)
        sd = np.std(diff)
        loa_low, loa_high = md - 1.96 * sd, md + 1.96 * sd
        plt.figure(figsize=(7, 5.5))
        plt.scatter(mean_val, diff, s=12, alpha=0.4)
        plt.axhline(md, color='r', linestyle='--', label=f'Mean Bias = {md:.3f}')
        plt.axhline(loa_low, color='g', linestyle='--', label=f'LoA Low = {loa_low:.3f}')
        plt.axhline(loa_high, color='g', linestyle='--', label=f'LoA High = {loa_high:.3f}')
        plt.xlabel('Mean of True and Predicted (N)')
        plt.ylabel('Pred - True (N)')
        plt.title('Bland–Altman Plot for Total Force')
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'bland_altman_total_force.png'), dpi=500)

    # 9) 位置误差 ECDF 曲线（新）
    if len(all_pos_err) > 0:
        errs = np.sort(np.array(all_pos_err))
        cdf = np.arange(1, errs.size + 1) / errs.size
        plt.figure(figsize=(7, 5.5))
        plt.plot(errs, cdf, 'b-')
        plt.xlabel('Localization Error (mm)')
        plt.ylabel('Cumulative Probability')
        plt.title('ECDF of Localization Error')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'ecdf_localization_error.png'), dpi=500)

    # 10) Hit@r 命中率-阈值曲线（新）
    if len(all_pos_err) > 0:
        radii = [1, 2, 3, 4, 5, 8, 10]
        acc = [float((np.array(all_pos_err) <= r).mean()) for r in radii]
        plt.figure(figsize=(7, 5.5))
        plt.plot(radii, acc, marker='o')
        plt.xlabel('Radius Threshold r (mm)')
        plt.ylabel('Hit@r')
        plt.ylim(0, 1)
        plt.title('Hit@r Curve')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'hit_at_r_curve.png'), dpi=500)

    # 11) 概率熵分布与误差相关（新）
    if len(entropy_list) > 0 and len(entropy_poserr_pair) > 0:
        # 熵直方图
        plt.figure(figsize=(7, 5.5))
        plt.hist(entropy_list, bins=30, edgecolor='k')
        plt.xlabel('Entropy H(p)')
        plt.ylabel('Frequency')
        plt.title('Distribution of Prediction Entropy')
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'entropy_hist.png'), dpi=500)
        # 熵-位置误差散点
        n = min(len(entropy_poserr_pair), len(entropy_list))
        # 为了对齐，使用前 n 个样本（两者顺序近似一致，仅用于展示趋势）
        plt.figure(figsize=(6.5, 6))
        plt.scatter(entropy_list[:n], entropy_poserr_pair[:n], s=10, alpha=0.4)
        if n > 1:
            k, b = np.polyfit(entropy_list[:n], entropy_poserr_pair[:n], 1)
            xx = np.linspace(min(entropy_list[:n]), max(entropy_list[:n]), 100)
            plt.plot(xx, k * xx + b, 'r-', lw=1.2)
        plt.xlabel('Entropy H(p)')
        plt.ylabel('Localization Error (mm)')
        plt.title('Entropy vs Localization Error')
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'entropy_vs_loc_error.png'), dpi=500)

    # 12) 保存中间数据，便于论文复现（新）
    np.save(os.path.join(output_dir, 'avg_loc_error.npy'), avg_loc_error)
    np.save(os.path.join(output_dir, 'avg_point_force_error.npy'), avg_point_force_error)
    np.save(os.path.join(output_dir, 'loc_error_std.npy'), loc_error_std)
    np.save(os.path.join(output_dir, 'point_force_abs_std.npy'), point_force_abs_std)
    np.save(os.path.join(output_dir, 'loc_error_count.npy'), loc_error_count)
    np.save(os.path.join(output_dir, 'point_force_count.npy'), point_force_count)
    np.save(os.path.join(output_dir, 'y_true_force.npy'), np.array(y_true_force))
    np.save(os.path.join(output_dir, 'y_pred_force.npy'), np.array(y_pred_force))
    np.save(os.path.join(output_dir, 'all_pos_err.npy'), np.array(all_pos_err))
    np.save(os.path.join(output_dir, 'all_total_force_mae.npy'), np.array(all_total_force_mae))


def concat_datasets(*datasets):
    from torch.utils.data import ConcatDataset
    return ConcatDataset(datasets)


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'使用设备: {device}')

    # --- 参数配置 ---
    output_res = 56
    gaussian_sigma = 3.0

    # 路径设置
    npy_path = f'{filename}.npy'
    model_path = f'{filename}.pth'
    test_dirs = ['dataset/test_4mm', 'dataset/test_8mm', 'dataset/test_12mm']

    # 新增：统一图像输出目录
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_dir = os.path.join('test_results', f'{model_name}_{filename}_{timestamp}')
    os.makedirs(output_dir, exist_ok=True)

    # 初始化数据集
    test_sets = []
    if 'vision_only' in model_name:
        print("为纯视觉模型加载数据集...")
        test_sets = [PressureDataset(d, is_train=False, output_res=output_res, gaussian_sigma=gaussian_sigma) for d in test_dirs if os.path.exists(d)]
    else: # magnetic_only 和融合模型都需要归一化参数
        print(f"为 '{model_name}' 加载数据集...")
        if os.path.exists(npy_path):
            norm_params = np.load(npy_path, allow_pickle=True).item()
            magnetic_mean = norm_params['magnetic_mean']
            magnetic_std = norm_params['magnetic_std']
            print('加载训练集归一化参数')
            print('magnetic_mean:', magnetic_mean)
            print('magnetic_std:', magnetic_std)
            # 纯磁场模型也需要传入归一化参数
            test_sets = [PressureDataset(d, is_train=False, magnetic_mean=magnetic_mean, magnetic_std=magnetic_std, output_res=output_res, gaussian_sigma=gaussian_sigma) for d in test_dirs if os.path.exists(d)]
        else:
            print(f"警告: 未找到归一化文件 '{npy_path}'。")
            print("将使用测试集自身的归一化参数，这可能导致结果不准确。")
            # 即使是纯磁场模型，也先创建一个实例来计算均值和标准差
            temp_sets = [PressureDataset(d, is_train=False, output_res=output_res, gaussian_sigma=gaussian_sigma) for d in test_dirs if os.path.exists(d)]
            if temp_sets:
                magnetic_mean = temp_sets[0].magnetic_mean
                magnetic_std = temp_sets[0].magnetic_std
                print('magnetic_mean:', magnetic_mean)
                print('magnetic_std:', magnetic_std)
                test_sets = [PressureDataset(d, is_train=False, magnetic_mean=magnetic_mean, magnetic_std=magnetic_std, output_res=output_res, gaussian_sigma=gaussian_sigma) for d in test_dirs if os.path.exists(d)]

    if not test_sets:
        print("错误：无法加载测试数据集，请检查路径。")
        return

    test_dataset = concat_datasets(*test_sets)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=4)
    
    model = load_model(model_path, device, output_res=output_res)
    # 在测试时, criterion 的参数应该与训练时一致
    criterion = MultiTaskLoss(pos_weight=2.0, force_weight=1.0, output_res=output_res).to(device)
    evaluate_model(model, test_loader, device, criterion=criterion, output_res=output_res, output_dir=output_dir)

if __name__ == '__main__':
    print(f"成功从 '{model_name}.py' 导入模块。")
    main()

'''

1、model_200_OS2_WIT_HD
全体样本平均位置误差: 0.68 mm
全体样本平均总力误差: 0.0765 N
高分辨率热力图各点平均力误差: 0.0016 N
14x14单元格平均力误差: 0.0105 N
测试集总loss: 0.104559
位置loss均值 (KLDiv): 0.043627
力loss均值 (Weighted L1 on Log): 0.017361

2、model_200_OS2_WIT_HD_NST
全体样本平均位置误差: 0.73 mm 
全体样本平均总力误差: 0.0855 N
高分辨率热力图各点平均力误差: 0.0017 N
14x14单元格平均力误差: 0.0102 N
测试集总loss: 0.114917
位置loss均值 (KLDiv): 0.047355
力loss均值 (Weighted L1 on Log): 0.020246

3、model_vision_only:
全体样本平均位置误差: 0.64 mm
全体样本平均总力误差: 0.1687 N
高分辨率热力图各点平均力误差: 0.0018 N
14x14单元格平均力误差: 0.0108 N
测试集总loss: 0.122449
位置loss均值 (KLDiv): 0.041884
力loss均值 (Weighted L1 on Log): 0.038668

4、model_magnetic_only
全体样本平均位置误差: 6.77 mm
全体样本平均总力误差: 0.3894 N
高分辨率热力图各点平均力误差: 0.0048 N
14x14单元格平均力误差: 0.0338 N
测试集总loss: 1.826091
位置loss均值 (KLDiv): 0.854229
力loss均值 (Weighted L1 on Log): 0.119703
'''