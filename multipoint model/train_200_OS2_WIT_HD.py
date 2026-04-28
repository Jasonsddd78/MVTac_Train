import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, ConcatDataset
from model_OS100 import MultiModalFusion, PressureDataset, MultiTaskLoss
import matplotlib.pyplot as plt
from tqdm import tqdm
import numpy as np
import os
import csv
from datetime import datetime

filename = 'ResNet18_200_OS2_WIT_HD_BCE'  # 模型文件名
training_epochs = 200  # 本次要训练的轮数 (设置为一个较高的上限)
T_max = 200 # 应该与 training_epochs 保持一致
early_stopping_patience = 20 # 如果验证损失连续20轮没有改善，则提前停止

def train_model(model, train_loader, val_loader, device, num_epochs=10, criterion=None,
                lr=1e-3, weight_decay=1e-4, batch_size=32, num_workers=8,
                start_epoch=0, csv_filename=None, train_losses=None, val_losses=None,
                optimizer=None, scheduler=None, checkpoint_path=None,
                patience=20, best_loss=float('inf')):
    if optimizer is None:
        optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    if scheduler is None:
        # T_max应为总训练轮数（如计划训练300轮就填300）
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=T_max)
    
    # 创建保存数据的目录
    save_dir = os.path.join('Backup', 'Datasave')
    os.makedirs(save_dir, exist_ok=True)
    
    # 创建CSV文件名（使用时间戳）
    if csv_filename is None:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        csv_filename = os.path.join(save_dir, f'training_loss_{timestamp}.csv')
    if checkpoint_path is None:
        checkpoint_path = os.path.join(save_dir, f'{filename}.pth')
    
    epochs_no_improve = 0 # 早停计数器
    if train_losses is None:
        train_losses = []
    if val_losses is None:
        val_losses = []
    
    # 如果csv文件不存在，写入参数信息和表头
    if not os.path.exists(csv_filename):
        with open(csv_filename, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['# Training Parameters'])
            writer.writerow(['T_max', T_max])
            writer.writerow(['filename', filename])
            writer.writerow(['csv_filename', csv_filename])
            writer.writerow(['learning_rate', lr])
            writer.writerow(['weight_decay', weight_decay])
            writer.writerow(['batch_size', batch_size])
            writer.writerow(['num_workers', num_workers])
            writer.writerow([])  # 空行分隔
            writer.writerow(['Epoch', 'Train Loss', 'Validation Loss'])
    
    for epoch in range(start_epoch, start_epoch + num_epochs):
        # 训练阶段
        model.train()
        epoch_train_loss = 0
        optimizer.zero_grad()
        
        # 学习率预热
        if epoch < 5:
            # 使用传递给函数的 lr 参数进行预热，而不是硬编码的值
            current_lr = lr * (epoch+1)/5
            for param_group in optimizer.param_groups:
                param_group['lr'] = current_lr
        
        pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{start_epoch + num_epochs}')
        for i, (images, magnetic, labels) in enumerate(pbar):
            # labels: (B, 14, 14)，支持多点标签
            images = images.to(device)
            magnetic = magnetic.to(device)
            labels = labels.to(device)  # (B, 14, 14)
            
            # 生成总力标签
            force_labels = labels.view(labels.size(0), -1).sum(dim=1, keepdim=True).to(device)
            position_labels = labels
            
            # 普通float32前向传播
            position_logit, force_log_pred, contact_logit = model(images, magnetic)
            loss, _, _, _ = criterion(position_logit, force_log_pred, contact_logit, position_labels, force_labels)
            
            loss.backward()
            
            if (i+1) % 4 == 0:
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad()
            
            epoch_train_loss += loss.item()
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        # 验证阶段
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for images, magnetic, labels in val_loader:
                images = images.to(device)
                magnetic = magnetic.to(device)
                labels = labels.to(device)
                
                force_labels = labels.view(labels.size(0), -1).sum(dim=1, keepdim=True).to(device)
                position_labels = labels
                
                position_logit, force_log_pred, contact_logit = model(images, magnetic)
                loss, _, _, _ = criterion(position_logit, force_log_pred, contact_logit, position_labels, force_labels)
                val_loss += loss.item()
        
        # 记录损失
        avg_train_loss = epoch_train_loss / len(train_loader)
        avg_val_loss = val_loss / len(val_loader)
        train_losses.append(avg_train_loss)
        val_losses.append(avg_val_loss)
        
        # 更新学习率
        scheduler.step()
        
        # 保存最佳模型和检查早停
        if avg_val_loss < best_loss:
            best_loss = avg_val_loss
            torch.save(model.state_dict(), f'{filename}.pth')
            epochs_no_improve = 0
            print(f'Epoch {epoch+1}: Train Loss {avg_train_loss:.4f} | Val Loss {avg_val_loss:.4f} (新低，模型已保存)')
        else:
            epochs_no_improve += 1
            print(f'Epoch {epoch+1}: Train Loss {avg_train_loss:.4f} | Val Loss {avg_val_loss:.4f} (无改善, 早停计数: {epochs_no_improve}/{patience})')

        # 实时写入csv
        with open(csv_filename, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([epoch+1, avg_train_loss, avg_val_loss])
        # 保存完整checkpoint
        torch.save({
            'model': model.state_dict(),
            'optimizer': optimizer.state_dict(),
            'scheduler': scheduler.state_dict(),
            'epoch': epoch,
            'train_losses': train_losses,
            'val_losses': val_losses,
            'csv_filename': csv_filename,
            'best_loss': best_loss
        }, checkpoint_path)
        
        # 检查是否需要早停
        if epochs_no_improve >= patience:
            print(f'\n验证损失已连续 {patience} 轮没有改善，触发早停。')
            break
            
    # 绘制损失曲线
    plt.figure(figsize=(8,7))
    plt.rcParams.update({'font.size': 20})
    plt.plot(train_losses, label='Train')
    plt.plot(val_losses, label='Val')
    plt.title('Training loss', fontsize=20)
    plt.xlabel('Epoch', fontsize=20)
    plt.ylabel('Loss', fontsize=20)
    plt.legend(fontsize=20)
    plt.tick_params(axis='both', which='major', labelsize=20)
    plt.savefig('Training loss.png', dpi=400)
    plt.show()
    return train_losses, val_losses

def concat_datasets(*datasets):
    return ConcatDataset(datasets)

def main():
    # 只需指定checkpoint_path，其它参数自动处理
    checkpoint_path = None  # None表示从头训练，否则填断点文件路径
    # checkpoint_path = f'Backup/Datasave/{filename}.pth'  # None表示从头训练，否则填断点文件路径
    epochs = training_epochs  # 本次要训练的轮数
    torch.manual_seed(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'使用设备: {device}')

    # 数据加载，支持多个训练/验证集文件夹
    train_dirs = ['dataset/train_4mm', 'dataset/train_8mm', 'dataset/train_12mm',
    'dataset/train_4mm_none_contact', 'dataset/train_8mm_none_contact', 'dataset/train_12mm_none_contact']
    val_dirs = ['dataset/validation_4mm', 'dataset/validation_8mm', 'dataset/validation_12mm',
    'dataset/validation_4mm_none_contact', 'dataset/validation_8mm_none_contact', 'dataset/validation_12mm_none_contact']
    
    # 统一计算归一化参数
    # 第一步：静默加载训练集以计算全局归一化参数
    temp_train_sets = [PressureDataset(d, is_train=True, verbose=False) for d in train_dirs if os.path.exists(d)]
    if not temp_train_sets:
        print("错误: 无法加载训练数据集来计算归一化参数。")
        return
        
    all_magnetic = np.concatenate([
        ds.all_magnetic_data for ds in temp_train_sets if hasattr(ds, 'all_magnetic_data') and len(ds.all_magnetic_data) > 0
    ], axis=0)
    
    magnetic_mean = np.mean(all_magnetic, axis=0) if len(all_magnetic) > 0 else np.zeros(12)
    magnetic_std = np.std(all_magnetic, axis=0) if len(all_magnetic) > 0 else np.ones(12)

    # 第二步：使用计算好的全局参数初始化最终的数据集
    train_sets = [PressureDataset(d, is_train=True, magnetic_mean=magnetic_mean, magnetic_std=magnetic_std) for d in train_dirs if os.path.exists(d)]
    val_sets = [PressureDataset(d, is_train=False, magnetic_mean=magnetic_mean, magnetic_std=magnetic_std) for d in val_dirs if os.path.exists(d)]

    if not train_sets or not val_sets:
        print("错误：无法加载训练或验证数据集。")
        return

    # 移除了合成多点数据的部分 - 回退到稳定版本

    train_set = concat_datasets(*train_sets)
    val_set = concat_datasets(*val_sets)
    
    # 保存归一化参数
    norm_params = {
        'magnetic_mean': magnetic_mean,
        'magnetic_std': magnetic_std
    }
    np.save(f'{filename}.npy', norm_params)
    print('magnetic_mean:',magnetic_mean)
    print('magnetic_std:',magnetic_std)
    
    # 设置参数
    batch_size = 256 # 根据可用的GPU内存大小设置
    num_workers = 8 # 根据可用的CPU核心数量设置
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True, prefetch_factor=4, persistent_workers=True)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True, prefetch_factor=4, persistent_workers=True)
    # 初始化模型
    model = MultiModalFusion().to(device)
    criterion = MultiTaskLoss(pos_weight=2.0, force_weight=1.0).to(device)
    train_losses, val_losses = [], []
    optimizer = None
    scheduler = None
    scaler = None # 移除GradScaler
    best_loss = float('inf') # 初始化best_loss
    # 断点续训
    if checkpoint_path is not None and os.path.exists(checkpoint_path):
        print(f'加载断点: {checkpoint_path}')
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint['model'])
        optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        optimizer.load_state_dict(checkpoint['optimizer'])
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=checkpoint['epoch'] + 1 + epochs)
        scheduler.load_state_dict(checkpoint['scheduler'])
        start_epoch = checkpoint['epoch'] + 1
        train_losses = checkpoint.get('train_losses', [])
        val_losses = checkpoint.get('val_losses', [])
        csv_filename = checkpoint.get('csv_filename', None)
        if csv_filename is None:
            # 兼容老checkpoint，自动生成新csv
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            save_dir = os.path.join('Backup', 'Datasave')
            os.makedirs(save_dir, exist_ok=True)
            csv_filename = os.path.join(save_dir, f'training_loss_{timestamp}.csv')
        best_loss = checkpoint.get('best_loss', float('inf'))
    else:
        # 从头训练
        start_epoch = 0
        train_losses = []
        val_losses = []
        # 自动创建新的csv文件名
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        save_dir = os.path.join('Backup', 'Datasave')
        os.makedirs(save_dir, exist_ok=True)
        csv_filename = os.path.join(save_dir, f'training_loss_{timestamp}.csv')
        best_loss = float('inf')
    num_epochs = epochs
    train_losses, val_losses = train_model(
        model, train_loader, val_loader, device, num_epochs=num_epochs, criterion=criterion,
        lr=4e-3, weight_decay=1e-4, batch_size=batch_size, num_workers=num_workers,
        start_epoch=start_epoch, csv_filename=csv_filename, train_losses=train_losses, val_losses=val_losses,
        optimizer=optimizer, scheduler=scheduler, checkpoint_path=checkpoint_path,
        patience=early_stopping_patience, best_loss=best_loss)
    
if __name__ == '__main__':
    main()

