import os

import pandas as pd
from data.base_dataset import BaseDataset, get_transform
from data.image_folder import make_dataset
from PIL import Image
import random


# 测试 his_loss 在数据集被切分成等量正负 patch 时的表现，之前的阴性 patch 过多
def convert_to_label(value):
    """将像素比例转换为二分类标签
    Args:
        value (float): 像素比例值
    Returns:
        int: 0 表示阴性，1 表示阳性，-1 表示忽略
    """
    if value <= 0.001:  # 阴性
        return 0
    elif value >= 0.01:  # 阳性 
        return 1
    return -1  # 忽略中间值


class IHCStainDataset(BaseDataset):
    """
    This dataset class can load unaligned/unpaired datasets.

    It requires two directories to host training images from domain A '/path/to/data/trainA'
    and from domain B '/path/to/data/trainB' respectively.
    You can train the model with the dataset flag '--dataroot /path/to/data'.
    Similarly, you need to prepare two directories:
    '/path/to/data/testA' and '/path/to/data/testB' during test time.
    """

    def __init__(self, opt):
        """Initialize this dataset class.

        Parameters:
            opt (Option class) -- stores all the experiment flags; needs to be a subclass of BaseOptions
        """
        BaseDataset.__init__(self, opt)

        self.dir_A = os.path.join(opt.dataroot, opt.phase + 'A')
        self.dir_B = os.path.join(opt.dataroot, opt.phase + 'B')

        if opt.phase == 'train':
            # 读取并处理metadata
            metadata_path = os.path.join(opt.dataroot, "metadata.csv")
            df = pd.read_csv(metadata_path)
            
            # 转换标签并过滤无效样本
            df['label'] = df.iloc[:, 1].apply(convert_to_label)
            df = df[df['label'] != -1]
            
            # # 可选：平衡正负样本
            # if opt.balance_samples:
            #     pos_samples = df[df['label'] == 1]
            #     neg_samples = df[df['label'] == 0]
            #     # 下采样较多的类别
            #     min_samples = min(len(pos_samples), len(neg_samples))
            #     pos_samples = pos_samples.sample(n=min_samples, random_state=42)
            #     neg_samples = neg_samples.sample(n=min_samples, random_state=42)
            #     df = pd.concat([pos_samples, neg_samples])
            
            self.img_info = df[['Image Name', 'White Pixel Ratio']].values.tolist()
            
        else:
            self.img_info = [(f, -1) for f in os.listdir(self.dir_A)]  # 测试时标签设为-1
        
        self.A_size = len(self.img_info)
        self.B_size = len(self.img_info)

        # 设置图像转换
        btoA = self.opt.direction == 'BtoA'
        input_nc = self.opt.output_nc if btoA else self.opt.input_nc
        output_nc = self.opt.input_nc if btoA else self.opt.output_nc
        self.transform_A = get_transform(self.opt, grayscale=(input_nc == 1))
        self.transform_B = get_transform(self.opt, grayscale=(output_nc == 1))

    def __getitem__(self, index):
        """获取一个数据点及其元数据
        Args:
            index (int): 数据索引
        Returns:
            dict: 包含以下键值对:
                - A (tensor): 输入域图像
                - B (tensor): 目标域图像
                - A_paths (str): A图像路径
                - B_paths (str): B图像路径
                - label (int): 标签 (仅训练阶段)
        """
        if self.opt.phase == 'train':
            name, label = self.img_info[index % self.A_size]  # make sure index is within then range
        else:
            name = self.img_info[index % self.A_size][0]
        A_path = os.path.join(self.dir_A, name)
        B_path = os.path.join(self.dir_B, name)
        
        # 读取并转换图像
        try:
            A_img = Image.open(A_path).convert('RGB')
            B_img = Image.open(B_path).convert('RGB')
        except Exception as e:
            print(f"Error loading image {name}: {str(e)}")
            # 返回数据集中的第一张图片作为替代
            return self.__getitem__(0)
        
        # 应用图像转换
        A = self.transform_A(A_img)
        B = self.transform_B(B_img)
        
        # 构建返回字典
        ret = {
            'A': A, 
            'B': B,
            'A_paths': A_path,
            'B_paths': B_path
        }
        
        if self.opt.phase == 'train':
            ret['label'] = float(label)
            
        return ret

    def __len__(self):
        """Return the total number of images in the dataset.

        As we have two datasets with potentially different number of images,
        we take a maximum of
        """
        return max(self.A_size, self.B_size)
