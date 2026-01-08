# #!/usr/bin/env bash
# set -euo pipefail

# # ====== 可改参数 ======
# GPU_ID=6
# EVAL_PY="eval.py"
# MODEL_PATH="/home/zhh/ULE_noise/unsupervised-light-enhance-ICLR2025/weights/NATlight/epoch_44.pth"

# DATA_SEQ_ROOT="/data_nvme/zhh/data/UAVDark135/UAVDark135/data_seq/"
# OUT_ROOT="/data_nvme/zhh/data/UAVDark135/UAVDark135/ULEN/"
# # ======================

# for data_dir in "${DATA_SEQ_ROOT}"/N*; do
#   [[ -d "$data_dir" ]] || continue

#   seq_name="$(basename "$data_dir")"
#   out_dir="${OUT_ROOT}/${seq_name}"

#   # 如果输出文件夹已存在，则认为跑过，跳过
#   if [[ -d "$out_dir" ]]; then
#     echo "[SKIP] ${seq_name} -> output exists: ${out_dir}"
#     continue
#   fi

#   # 不存在才创建并运行
#   mkdir -p "$out_dir"

#   echo "=================================================="
#   echo "[RUN] seq=${seq_name}"
#   echo "  data_test:     ${data_dir}"
#   echo "  output_folder: ${out_dir}"
#   echo "=================================================="

#   CUDA_VISIBLE_DEVICES="${GPU_ID}" python "${EVAL_PY}" \
#     --data_test "${data_dir}" \
#     --model "${MODEL_PATH}" \
#     --output_folder "${out_dir}"
# done

# echo "All done."


#!/usr/bin/env bash 
set -euo pipefail

# ====== 可改参数 ======
GPU_ID=6
EVAL_PY="eval.py"
MODEL_PATH="/home/zhh/ULE_noise/unsupervised-light-enhance-ICLR2025/weights/U3D3/epoch_37.pth"

DATA_SEQ_ROOT="/data_nvme/zhh/data/NAT2024-2/NAT2024-2/data_seq"
OUT_ROOT="/data_nvme/zhh/data/NAT2024-2/NAT2024-2/ULEN"
# ======================

# 遍历所有子文件夹
for data_dir in "${DATA_SEQ_ROOT}"/*; do
  # 跳过非文件夹
  [[ -d "$data_dir" ]] || continue
  
  seq_name="$(basename "$data_dir")"
  out_dir="${OUT_ROOT}/${seq_name}"

  # 如果输出文件夹已存在，则认为跑过，跳过
  if [[ -d "$out_dir" ]]; then
    echo "[SKIP] ${seq_name} -> output exists: ${out_dir}"
    continue
  fi

  # 不存在才创建并运行
  mkdir -p "$out_dir"

  echo "=================================================="
  echo "[RUN] seq=${seq_name}"
  echo "  data_test:     ${data_dir}"
  echo "  output_folder: ${out_dir}"
  echo "=================================================="

  # 执行 Python 脚本
  CUDA_VISIBLE_DEVICES="${GPU_ID}" python "${EVAL_PY}" \
    --data_test "${data_dir}" \
    --model "${MODEL_PATH}" \
    --output_folder "${out_dir}"
done

echo "All done."
