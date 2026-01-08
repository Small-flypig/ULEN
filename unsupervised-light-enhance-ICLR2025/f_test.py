import torch
import torchvision
import os
from dct_util import dct_2d, idct_2d, low_pass, low_pass_and_shuffle, high_pass
from torchvision import transforms
from PIL import Image
from torchvision.transforms import Compose, ToTensor
import numpy as np

class FilterProcessing:
    def __init__(self, device='cuda'):
        self.device = device

    def forward(self, img_path):
        # 加载图像
        img = self.load_img(img_path)
        img = self.transform2()(img).unsqueeze(0).to(self.device)  # 使用与之前一致的 transform2 处理图像
        
        _, _, h, w = img.shape
        depth = min(h, w) // 10
        mean_c = img.mean(dim=1).unsqueeze(1)

        # DCT变换
        f0 = dct_2d(img, norm='ortho')
        
        # 低通滤波并归一化
        f1 = low_pass(f0, 3 * depth).to(self.device)
        f1 = self.normalize_image(f1)

        # 低通滤波并混合频率
        f2 = low_pass_and_shuffle(f0, depth).to(self.device)
        f2 = self.normalize_image(f2)

        # 高通滤波（无需归一化）
        f3 = high_pass(low_pass(f0, 4 * depth), 2 * depth).to(self.device)
        f4 = high_pass(f0, 5 * depth).to(self.device)
        f5 = high_pass(f0, 4 * depth).to(self.device)
        f6 = high_pass(f0, 7 * depth).to(self.device)

        # 逆DCT转换回空域并保存
        f1_recon = idct_2d(f1, norm='ortho')
        f2_recon = idct_2d(f2, norm='ortho')
        f3_recon = idct_2d(f3, norm='ortho')
        f4_recon = idct_2d(f4, norm='ortho')
        f5_recon = idct_2d(f5, norm='ortho')
        f6_recon = idct_2d(f6, norm='ortho')

        # 保存中间结果到data目录
        data_dir = "./results"  # 修改为保存的路径
        os.makedirs(data_dir, exist_ok=True)

        # 假设img是batch中的第一张图像
        batch_idx = 0

        # 保存原始输入图像
        self.save_image(img[batch_idx], os.path.join(data_dir, "input_image.png"))

        # 保存各个频段的重建结果
        self.save_image(f1_recon[batch_idx], os.path.join(data_dir, "f1_low_freq_3depth.png"))
        self.save_image(f2_recon[batch_idx], os.path.join(data_dir, "f2_low_shuffle_depth.png"))
        self.save_image(f3_recon[batch_idx], os.path.join(data_dir, "f3_band_pass.png"))
        self.save_image(f4_recon[batch_idx], os.path.join(data_dir, "f4_high_freq_5depth.png"))
        self.save_image(f5_recon[batch_idx], os.path.join(data_dir, "f5_high_freq_4depth.png"))
        self.save_image(f6_recon[batch_idx], os.path.join(data_dir, "f6_high_freq_7depth.png"))

        # 合并所有频段并保存
        ff = torch.cat([f1, f2, f3, f4], dim=1)
        ff = idct_2d(ff, norm='ortho')

        input_combined = torch.cat([img, mean_c, ff], dim=1)

        # 模拟后续的处理步骤（例如卷积等）
        # x_1 = self.conv1(input_combined)  # 如果有卷积层
        # illu_fea = self.depth_conv(x_1)
        # illu_map = self.conv2(illu_fea)

        # 此处可保存最终光照估计结果
        # self.save_image(illu_map[batch_idx], os.path.join(data_dir, "illumination_map.png"))

        return f1_recon, f2_recon, f3_recon, f4_recon, f5_recon, f6_recon

    def transform2(self):
        return Compose([
            ToTensor(),
        ])

    def load_img(self, img_path):
        # 加载图像并转换为 RGB 格式
        img = Image.open(img_path).convert('RGB')
        return img

    def normalize_image(self, x):
        # 对低通滤波结果进行归一化
        return (x - torch.min(x)) / (torch.max(x) - torch.min(x))

    def save_image(self, img_data, save_path):
        # 确保输入的图像数据是 PyTorch 张量
        assert isinstance(img_data, torch.Tensor), "img_data 必须是一个 PyTorch 张量"
        img_data = img_data[0]
        
        # 转置为 (h, w, 3)
        img_data = img_data.permute(1, 2, 0)
        
        # 将数据从 PyTorch 张量转换为 NumPy 数组
        img_data = img_data.cpu().numpy()
        
        # 将数据转换为 8 位无符号整数（假设数据在 0-1 范围内）
        img_data = (img_data * 255).astype(np.uint8)
        
        # 创建 PIL 图像对象
        img = Image.fromarray(img_data)
        
        # 保存图像
        img.save(save_path)


# 示例使用
if __name__ == "__main__":
    # 创建一个实例并调用forward方法
    processor = FilterProcessing(device='cuda')
    img_path = '/data_nvme/zhh/data/LOL/eval15/low/22.png'  # 替换为实际图片路径
    results = processor.forward(img_path)
    print("Filter processing completed, results saved.")

