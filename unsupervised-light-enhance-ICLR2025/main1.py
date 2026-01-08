import os
import torch
from torchvision import transforms
import argparse
import random
import shutil
import lpips
import torch.optim as optim
import torch.backends.cudnn as cudnn
import torch.optim.lr_scheduler as lrs
from torch.utils.data import DataLoader
from net.lformer import net
from data import get_training_set, get_eval_set
from utils import *
from torch.utils.tensorboard import SummaryWriter

# 新增：用于部分旧函数（即使现在不用，为了脚本完整性）
import numpy as np
import cv2
from PIL import Image

# 新增：无参考 IQA 指标库 pyiqa（BRISQUE、CLIP-IQA 都在这里）
import pyiqa

# Training settings
parser = argparse.ArgumentParser(description='PairLIE')
parser.add_argument('--batchSize', type=int, default=1, help='training batch size')
parser.add_argument('--nEpochs', type=int, default=100, help='number of epochs to train for')
parser.add_argument('--snapshots', type=int, default=1, help='Snapshots')
parser.add_argument('--start_iter', type=int, default=1, help='Starting Epoch')
parser.add_argument('--lr', type=float, default=1e-5, help='Learning Rate. Default=1e-4')
parser.add_argument('--gpu_mode', type=bool, default=True)
parser.add_argument('--threads', type=int, default=0, help='number of threads for data loader to use')
parser.add_argument('--decay', type=int, default='100', help='learning rate decay type')
parser.add_argument('--gamma', type=float, default=0.5, help='learning rate decay factor for step decay')
parser.add_argument('--seed', type=int, default=123, help='random seed to use. Default=32')
parser.add_argument('--data_train', type=str, default='/data_nvme/zhh/data/NAT2021/select/')
parser.add_argument('--data_val', type=str, default='/data_nvme/zhh/data/U3D/U3D/lowlight/test/')
# 对于无 GT 数据集，label_dir 可以忽略，不再在代码中使用
parser.add_argument('--label_dir', type=str, default='/data_nvme/zhh/data/lol-v2/LOL-v2/Real_captured/Test/Normal/')
parser.add_argument('--rgb_range', type=int, default=1, help='maximum value of RGB')
parser.add_argument('--save_folder', default='weights/full_loss/', help='Location to save checkpoint models')
parser.add_argument('--logroot', default='logs/tiaocan_loss0.1', help='Location to save logs')
parser.add_argument('--output_folder', default='results/', help='Location to save checkpoint models')
parser.add_argument('--resize_factor', type=float, default=0.5, help='Resize factor for input images')  # 新增：控制下采样的比例
parser.add_argument('--light_patch',type=int, default=64, help='Lexp_patch')
opt = parser.parse_args()

def seed_torch(seed=opt.seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)

seed_torch()
cudnn.benchmark = True

# 全局步数，用于 TensorBoard 的 loss 曲线
global_step = 0

def train():
    global global_step
    model.train()
    loss_print = 0

    #l_e = L_exp(48, 0.5)
    l_e = L_exp(opt.light_patch,0.5)
    l_color = L_color()
    l_spa = L_spa()
    l_tv = L_TV()

    for iteration, batch in enumerate(training_data_loader, 1):

        input, file1 = batch[0], batch[1]
        input = input.cuda()
        mask1, mask2 = generate_mask_pair(input)
        im1 = generate_subimages(input, mask1)
        im2 = generate_subimages(input, mask2)

        im2 = gamma_correction(im2)
        im1 = im1.cuda()
        im2 = im2.cuda()

        L1, el1, R1, X1, I1 = model(im1)
        L2, el2, R2, X2, _ = model(im2)
        _, _, _, _, R3 = model(input)
        sub_r1 = generate_subimages(R3, mask1)
        sub_r2 = generate_subimages(R3, mask2)

        I1 = torch.clamp(I1, 0, 1)
        el1 = torch.clamp(el1, 0, 1)
        X1 = torch.clamp(X1, 0, 1)
        R1 = torch.clamp(R1, 0, 1)
        R2 = torch.clamp(R2, 0, 1)

        loss1 = C_loss(R1, R2) + C_loss(R1 - R2, sub_r1 - sub_r2) * 0.5
        loss2 = R_loss(L1, R1, im1, X1)
        loss3 = P_loss(im1, X1)
        loss4 = l_e(I1) + 0.1 * torch.mean(l_spa(X1, I1)) + 0.1 * l_tv(I1) + 0.5 * torch.mean(l_color(I1))

        loss = loss1 + loss2 + loss3 * 500 + loss4

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # === 新增：训练 loss 写入 TensorBoard ===
        global_step += 1
        writer.add_scalar('train/total_loss', loss.item(), global_step)
        writer.add_scalar('train/loss1_C', loss1.item(), global_step)
        writer.add_scalar('train/loss2_R', loss2.item(), global_step)
        writer.add_scalar('train/loss3_Px500', (loss3 * 500).item(), global_step)
        writer.add_scalar('train/loss4_reg', loss4.item(), global_step)

        loss_print = loss_print + loss.item()
        if iteration % 100 == 0:
            print("===> Epoch[{}]({}/{}): Loss: {:.4f} || Learning rate: lr={}.".format(
                epoch, iteration, len(training_data_loader), loss_print, optimizer.param_groups[0]['lr']))
            loss_print = 0

def checkpoint(epoch):#该函数功能是保存模型
    model_out_path = opt.save_folder + "epoch_{}.pth".format(epoch)
    torch.save(model.state_dict(), model_out_path)
    print("Checkpoint saved to {}".format(model_out_path))

# ====== 以下 PSNR / SSIM 的函数可以保留，但后面不再使用（无 GT 数据集） ======
def ssim(prediction, target):
    C1 = (0.01 * 255) ** 2
    C2 = (0.03 * 255) ** 2
    img1 = prediction.astype(np.float64)
    img2 = target.astype(np.float64)
    kernel = cv2.getGaussianKernel(11, 1.5)
    window = np.outer(kernel, kernel.transpose())
    mu1 = cv2.filter2D(img1, -1, window)[5:-5, 5:-5]
    mu2 = cv2.filter2D(img2, -1, window)[5:-5, 5:-5]
    mu1_sq = mu1 ** 2
    mu2_sq = mu2 ** 2
    mu1_mu2 = mu1 * mu2
    sigma1_sq = cv2.filter2D(img1 ** 2, -1, window)[5:-5, 5:-5] - mu1_sq
    sigma2_sq = cv2.filter2D(img2 ** 2, -1, window)[5:-5, 5:-5] - mu2_sq
    sigma12 = cv2.filter2D(img1 * img2, -1, window)[5:-5, 5:-5] - mu1_mu2
    ssim_map = ((2 * mu1_mu2 + C1) *
                (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) *
                                       (sigma1_sq + sigma2_sq + C2))
    return ssim_map.mean()

def calculate_ssim(target, ref):
    img1 = np.array(target, dtype=np.float64)
    img2 = np.array(ref, dtype=np.float64)
    if not img1.shape == img2.shape:
        raise ValueError('Input images must have the same dimensions.')
    if img1.ndim == 2:
        return ssim(img1, img2)
    elif img1.ndim == 3:
        if img1.shape[2] == 3:
            ssims = []
            for i in range(3):
                ssims.append(ssim(img1[:, :, i], img2[:, :, i]))
            return np.array(ssims).mean()
        elif img1.shape[2] == 1:
            return ssim(np.squeeze(img1), np.squeeze(img2))
    else:
        raise ValueError('Wrong input image dimensions.')

def calculate_psnr(target, ref):
    img1 = np.array(target, dtype=np.float32)
    img2 = np.array(ref, dtype=np.float32)
    diff = img1 - img2
    psnr = 10.0 * np.log10(255.0 * 255.0 / np.mean(np.square(diff)))
    return psnr

# ====== 设备 & 数据 ======
cuda = opt.gpu_mode
if cuda and not torch.cuda.is_available():
    raise Exception("No GPU found, please run without --cuda")
device = "cuda" if torch.cuda.is_available() else "cpu"

# 新增：对输入图像进行下采样

def resize_image(input_image, factor=0.5):
    if isinstance(input_image, Image.Image):  # 确保是PIL Image类型
        # 获取输入图像的尺寸 (宽度, 高度)
        width, height = input_image.size
        new_width = int(width * factor)
        new_height = int(height * factor)
        transform = transforms.Compose([
            transforms.Resize((new_height, new_width)),  # PIL 图片缩放
            transforms.ToTensor()  # 转换为 Tensor
        ])
        return transform(input_image)  # 返回 Tensor 类型
    
    elif isinstance(input_image, torch.Tensor):  # 如果是Tensor类型
        # 获取Tensor的尺寸 (C, H, W)
        _, height, width = input_image.shape
        new_width = int(width * factor)
        new_height = int(height * factor)

        # 使用 PyTorch 的 interpolate 方法进行下采样
        # 注意：F.interpolate 的 scale_factor 是一个浮动值，因此 factor 可以直接作为 scale_factor 的输入
        return F.interpolate(input_image.unsqueeze(0), size=(new_height, new_width), mode='bilinear', align_corners=False).squeeze(0)
    else:
        raise ValueError("Unsupported image format")


print('===> Loading datasets')
train_set = get_training_set(opt.data_train)
training_data_loader = DataLoader(dataset=train_set, num_workers=opt.threads,
                                  batch_size=opt.batchSize, shuffle=True)
test_set = get_eval_set(opt.data_val)
testing_data_loader = DataLoader(dataset=test_set, num_workers=opt.threads,
                                 batch_size=1, shuffle=False)

print('===> Building model ')
model = net().cuda()
optimizer = optim.Adam(model.parameters(), lr=opt.lr, betas=(0.9, 0.999), eps=1e-8)

writer = SummaryWriter(opt.logroot)

# === 新增：把模型结构写入 TensorBoard（graph） ===
try:
    sample_batch = next(iter(training_data_loader))
    sample_input = sample_batch[0].cuda()
    writer.add_graph(model, sample_input)
    del sample_batch, sample_input
    print("Model graph has been written to TensorBoard.")
except Exception as e:
    print("Failed to write model graph to TensorBoard:", e)

milestones = []
for i in range(1, opt.nEpochs + 1):
    if i % opt.decay == 0:
        milestones.append(i)

scheduler = lrs.MultiStepLR(optimizer, milestones, opt.gamma)

score_best = 0
if not os.path.exists(opt.save_folder):
    os.mkdir(opt.save_folder)

# === 新增：创建无参考 IQA 指标（BRISQUE + CLIP-IQA） 由于显存不够，后面没再用===
# 只在验证阶段用作监控，不参与反向传播
brisque_metric = pyiqa.create_metric('brisque', device=device)
clipiqa_metric = pyiqa.create_metric('clipiqa', device=device)
niqe_metric = pyiqa.create_metric('niqe', device=device)  # 添加 NIQE 指标

for epoch in range(opt.start_iter, opt.nEpochs + 1):
    train()
    scheduler.step()

    if epoch % opt.snapshots == 0:
        checkpoint(epoch)

        # ===== 无参考验证：对测试集的增强结果计算 BRISQUE 和 CLIP-IQA =====
        avg_brisque = 0.0
        avg_clipiqa = 0.0
        avg_niqe = 0.0
        n = 0

        model.eval()
        with torch.no_grad():
            for batch in testing_data_loader:
                n += 1
                input, name = batch[0], batch[1]
                input = input.cuda()
                print(name)

                # 对输入图像进行下采样
                input_resized = resize_image(input[0], factor=0.5).unsqueeze(0).cuda()

                # 前向推理
                L, el, R, X, I = model(input_resized)
                I = torch.clamp(I, 0, 1)

                # BRISQUE：数值越小质量越好
                brisque_score = brisque_metric(I).item()
                # CLIP-IQA：数值一般越大质量越好
                clipiqa_score = clipiqa_metric(I).item()
                
                niqe_score = niqe_metric(I).item()

                avg_brisque += brisque_score
                avg_clipiqa += clipiqa_score
                avg_niqe+=niqe_score

        model.train()
        avg_brisque = avg_brisque / n
        avg_clipiqa = avg_clipiqa / n
        avg_niqe=avg_niqe / n
        # 写入 TensorBoard
        writer.add_scalar('val/brisque', avg_brisque, epoch)
        writer.add_scalar('val/clipiqa', avg_clipiqa, epoch)
        writer.add_scalar('val/niqe', avg_niqe, epoch)
        print("===> Avg.BRISQUE: {:.4f} ".format(avg_brisque))
        print("===> Avg.CLIP-IQA: {:.4f} ".format(avg_clipiqa))
        print("===> Avg.niqe: {:.4f} ".format(avg_niqe))
