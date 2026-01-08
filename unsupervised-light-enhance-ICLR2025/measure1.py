import os
import torch
import cv2
import numpy as np
from PIL import Image
import pyiqa  # 用于 BRISQUE, NIQE, CLIP-IQA
from torchvision import transforms  # 这个是新引入的

# 计算 BRISQUE、NIQE 和 CLIP-IQA 的函数（无参考指标）
def process_video_metrics(video):
    # 用来累加每个视频的指标
    total_sum_brisque = 0
    total_sum_niqe = 0
    total_sum_clip_iqa = 0
    total_frames = 0  # 总帧数

    # 创建 BRISQUE、NIQE 和 CLIP-IQA 的模型
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    brisque_metric = pyiqa.create_metric('brisque', device=device)
    niqe_metric = pyiqa.create_metric('niqe', device=device)
    clipiqa_metric = pyiqa.create_metric('clipiqa', device=device)

    # 遍历每个视频帧
    for idx, img in enumerate(video):
        print(f"Processing frame {idx + 1}")  # 打印当前正在处理的帧

        # 将图像转换为 RGB
        img_rgb = np.array(img)

        # 手动将图像转换为 Tensor（替代 pyiqa.img2tensor）
        transform = transforms.ToTensor()
        im_tensor = transform(img_rgb).unsqueeze(0).to(device)
        
        # 计算 BRISQUE、NIQE 和 CLIP-IQA 分数
        brisque_score = brisque_metric(im_tensor).item()
        niqe_score = niqe_metric(im_tensor).item()
        clip_iqa_score = clipiqa_metric(im_tensor).item()

        # 累加指标值
        total_sum_brisque += brisque_score
        total_sum_niqe += niqe_score
        total_sum_clip_iqa += clip_iqa_score

        total_frames += 1

        print(f'Frame {idx}: BRISQUE={brisque_score}, NIQE={niqe_score}, CLIP-IQA={clip_iqa_score}')

    # 返回总和和帧数
    return total_sum_brisque, total_sum_niqe, total_sum_clip_iqa, total_frames


class SimpleDataset:
    def __init__(self, dataset_root):
        """
        初始化数据集，加载数据路径。
        dataset_root：数据集根目录，包含多个视频子文件夹。
        """
        self.dataset_root = dataset_root
        self.video_paths = []

        # 遍历数据集根目录，找到所有子文件夹（每个子文件夹表示一个视频）
        for video_dir in os.listdir(dataset_root):
            video_path = os.path.join(dataset_root, video_dir)
            if os.path.isdir(video_path):
                print(f"Found video folder: {video_dir}")  # 打印找到的视频文件夹

                # 只加载 I 文件夹中的图像
                i_folder_path = os.path.join(video_path, 'I')  # 指定只加载 I 文件夹
                if os.path.isdir(i_folder_path):
                    frame_paths = sorted([os.path.join(i_folder_path, frame) for frame in os.listdir(i_folder_path) if frame.endswith('.jpg') or frame.endswith('.png')])
                    if frame_paths:  # 确保文件夹内有图像文件
                        print(f"Found {len(frame_paths)} frames in video {video_dir}")  # 打印视频帧的数量
                        self.video_paths.append({
                            'video_name': video_dir,
                            'frame_paths': frame_paths
                        })
                    else:
                        print(f"No frames found in I folder of video {video_dir}")  # 如果没有找到图像文件，打印提示
                else:
                    print(f"Folder 'I' not found in video {video_dir}")

    def __len__(self):
        """
        返回数据集中视频的数量
        """
        return len(self.video_paths)

    def __getitem__(self, index):
        """
        获取某个视频的数据
        """
        video_data = self.video_paths[index]
        video_name = video_data['video_name']
        frame_paths = video_data['frame_paths']

        frames = []
        for frame_path in frame_paths:
            # 这里按需加载图像
            img = Image.open(frame_path).convert('RGB')
            frames.append(img)

        return video_name, frames


if __name__ == '__main__':
    # 配置数据集根目录
    dataset_root = '/data_nvme/zhh/data/NAT2021/result_U3D3_2'  # 你的视频数据集路径

    # 初始化数据集
    dataset = SimpleDataset(dataset_root)

    # 初始化总和和总帧数
    total_sum_brisque = 0
    total_sum_niqe = 0
    total_sum_clip_iqa = 0
    total_frames = 0

    # 遍历数据集中的视频和帧
    for v_idx in range(len(dataset)):
        video_name, video_frames = dataset[v_idx]
        print(f'\nProcessing video: {video_name}')

        # 计算视频帧的无参考指标（BRISQUE、NIQE、CLIP-IQA）
        sum_brisque, sum_niqe, sum_clip_iqa, frames = process_video_metrics(video_frames)

        print(f"Video {video_name} - BRISQUE={sum_brisque}, NIQE={sum_niqe}, CLIP-IQA={sum_clip_iqa}")

        # 汇总所有视频的指标
        total_sum_brisque += sum_brisque
        total_sum_niqe += sum_niqe
        total_sum_clip_iqa += sum_clip_iqa

        total_frames += frames

    # 计算最终的平均无参考指标
    if total_frames > 0:
        avg_brisque = total_sum_brisque / total_frames
        avg_niqe = total_sum_niqe / total_frames
        avg_clip_iqa = total_sum_clip_iqa / total_frames

        print("===> Final Avg.BRISQUE: {:.4f}".format(avg_brisque))
        print("===> Final Avg.NIQE: {:.4f}".format(avg_niqe))
        print("===> Final Avg.CLIP-IQA: {:.4f}".format(avg_clip_iqa))
    else:
        print("No frames found, skipping metric calculation.")
