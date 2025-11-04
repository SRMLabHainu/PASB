from torch import nn
import torch.nn.functional as F


class MultiScalePCSLoss(nn.Module):
    def __init__(self, patch_sizes=[8, 16, 32]):
        super().__init__()
        self.patch_sizes = patch_sizes
        
    def forward(self, img1, img2, label=-1):
        """
        计算多个尺度下的PCS损失并加权求和
        
        参数:
        img1 (Tensor): 第一张图像，形状为 (batch_size, channels, height, width)
        img2 (Tensor): 第二张图像，形状为 (batch_size, channels, height, width)
        label (int): 图像标签，用于调整不同类别的损失权重
        
        返回:
        loss (Tensor): 加权后的多尺度颜色统计损失
        """
        total_loss = 0
        weights = [0.2, 0.3, 0.5]  # 不同尺度的权重
        
        # 根据标签设置权重
        if label == 1:
            lambda_mean = 0.5
            lambda_std = 1.0
        elif label == 0:
            lambda_mean = 1.0
            lambda_std = 2.0
        else:
            lambda_mean = 1.0
            lambda_std = 1.0
            
        for size, weight in zip(self.patch_sizes, weights):
            # 对当前patch size计算PCS loss
            batch_size, channels, height, width = img1.shape
            
            # 将图像分块
            patches1 = img1.unfold(2, size, size).unfold(3, size, size)
            patches2 = img2.unfold(2, size, size).unfold(3, size, size)
            
            # 调整维度顺序
            patches1 = patches1.permute(0, 2, 3, 1, 4, 5)
            patches2 = patches2.permute(0, 2, 3, 1, 4, 5)
            
            # 计算每个patch的均值和方差
            mean1 = patches1.contiguous().view(-1, channels, size, size).mean(dim=[2, 3])
            std1 = patches1.contiguous().view(-1, channels, size, size).std(dim=[2, 3])
            mean2 = patches2.contiguous().view(-1, channels, size, size).mean(dim=[2, 3])
            std2 = patches2.contiguous().view(-1, channels, size, size).std(dim=[2, 3])
            
            # 计算当前尺度的损失
            mean_loss = F.mse_loss(mean1, mean2)
            std_loss = F.mse_loss(std1, std2)
            current_loss = lambda_mean * mean_loss + lambda_std * std_loss
            
            # 加权累加
            total_loss += weight * current_loss
            
        return total_loss

# 原始的PatchColorStatLoss保持不变，以保持向后兼容
class PatchColorStatLoss(nn.Module):
    def __init__(self):
        super(PatchColorStatLoss, self).__init__()

    def forward(self, img1, img2, label=-1, patch_size=32):
        """
        计算图像分块后在颜色通道上的均值和方差的均方误差损失。

        参数:
        img1 (Tensor): 第一张图像，形状为 (batch_size, channels, height, width)
        img2 (Tensor): 第二张图像，形状为 (batch_size, channels, height, width)
        patch_size (int): 分块大小，默认为32

        返回:
        loss (Tensor): 颜色统计损失
        """
        # 获取图像尺寸
        batch_size, channels, height, width = img1.shape

        if label == 1:
            lambda_mean = 0.5
            lambda_std = 1.
        elif label == 0:
            lambda_mean = 1
            lambda_std = 2
        else:
            lambda_mean = 1
            lambda_std = 1

        # 将图像reshape成分块形式
        patches1 = img1.unfold(2, patch_size, patch_size).unfold(3, patch_size, patch_size)
        patches2 = img2.unfold(2, patch_size, patch_size).unfold(3, patch_size, patch_size)

        patches1 = patches1.permute(0, 2, 3, 1, 4, 5)
        patches2 = patches2.permute(0, 2, 3, 1, 4, 5)

        mean1 = patches1.contiguous().view(-1, channels, patch_size, patch_size).mean(dim=[2, 3])
        std1 = patches1.contiguous().view(-1, channels, patch_size, patch_size).std(dim=[2, 3])
        mean2 = patches2.contiguous().view(-1, channels, patch_size, patch_size).mean(dim=[2, 3])
        std2 = patches2.contiguous().view(-1, channels, patch_size, patch_size).std(dim=[2, 3])

        mean_loss = F.mse_loss(mean1, mean2)
        std_loss = F.mse_loss(std1, std2)

        loss = lambda_mean * mean_loss + lambda_std * std_loss
        return loss
