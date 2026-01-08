import os
import cv2
import numpy as np

# ====== 1) 修改为你的图片路径 ======
img_path = "/data_nvme/zhh/data/U3D/U3D/lowlight/test/0907.jpg"   # e.g. "/mnt/data/xxx.png" 或 "./xxx.jpg"
out_dir = "rgb_channels_out"
os.makedirs(out_dir, exist_ok=True)

# ====== 2) 读取图片（OpenCV 默认 BGR）======
img_bgr = cv2.imread(img_path, cv2.IMREAD_COLOR)
if img_bgr is None:
    raise FileNotFoundError(f"无法读取图片: {img_path}")

b, g, r = cv2.split(img_bgr)

# ====== 可选：为了看暗部细节，把图拉伸到 0~255 ======
def normalize_u8(ch):
    ch = ch.astype(np.float32)
    mn, mx = float(ch.min()), float(ch.max())
    if mx - mn < 1e-6:
        return np.zeros_like(ch, dtype=np.uint8)
    ch = (ch - mn) / (mx - mn) * 255.0
    return ch.clip(0, 255).astype(np.uint8)

DO_NORMALIZE = False  # True 会输出 *_norm.png

# ====== 3) 保存灰度形式的单通道强度图 ======
cv2.imwrite(os.path.join(out_dir, "B_gray.png"), b)
cv2.imwrite(os.path.join(out_dir, "G_gray.png"), g)
cv2.imwrite(os.path.join(out_dir, "R_gray.png"), r)

# ====== 4) RGB 三通道均值图（灰度）======
mean_gray = ((r.astype(np.float32) + g.astype(np.float32) + b.astype(np.float32)) / 3.0)
mean_gray_u8 = np.round(mean_gray).clip(0, 255).astype(np.uint8)
cv2.imwrite(os.path.join(out_dir, "RGB_mean_gray.png"), mean_gray_u8)

# ====== 5) 保存“仅保留单通道颜色”的彩色图（其余置 0）======
zeros = np.zeros_like(b, dtype=b.dtype)

B_color = cv2.merge([b, zeros, zeros])   # (B,0,0)
G_color = cv2.merge([zeros, g, zeros])   # (0,G,0)
R_color = cv2.merge([zeros, zeros, r])   # (0,0,R)

cv2.imwrite(os.path.join(out_dir, "B_color.png"), B_color)
cv2.imwrite(os.path.join(out_dir, "G_color.png"), G_color)
cv2.imwrite(os.path.join(out_dir, "R_color.png"), R_color)

# ====== 6) 可选归一化输出，便于观察暗部 ======
if DO_NORMALIZE:
    cv2.imwrite(os.path.join(out_dir, "B_gray_norm.png"), normalize_u8(b))
    cv2.imwrite(os.path.join(out_dir, "G_gray_norm.png"), normalize_u8(g))
    cv2.imwrite(os.path.join(out_dir, "R_gray_norm.png"), normalize_u8(r))
    cv2.imwrite(os.path.join(out_dir, "RGB_mean_gray_norm.png"), normalize_u8(mean_gray_u8))

print("已输出到：", os.path.abspath(out_dir))
print("包含：R/G/B 单通道灰度、RGB_mean_gray、以及 R/G/B 单通道彩色图")