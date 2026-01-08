python main.py --save_folder weights/LOLv1/ --logroot logs/your_log/ --data_train your_train_data \
--data_val your_val_data --referance_val the_high_quality_val_data --lr 1e-5 \
--light_patch 64 --loss_weights [1, 0.1, 0.1, 0.5]

python main.py --save_folder weights/LOLv2/ --logroot logs/your_log/ --data_train your_train_data \
--data_val your_val_data --referance_val the_high_quality_val_data --lr 5e-6 \
--light_patch 64 --loss_weights [1, 0.1, 0.1, 0.5]

python main.py --save_folder weights/SICE/ --logroot logs/your_log/ ---data_train your_train_data \
--data_val your_val_data --referance_val the_high_quality_val_data --lr 1e-5 \
--light_patch 32 --loss_weights [1, 0.1, 0.1, 0.01]


python main.py --save_folder weights/LOLv2/ --logroot logs/your_log/ \
--data_train /data_nvme/zhh/data/lol-v2/LOL-v2/Real_captured/Train/ \
--data_val /data_nvme/zhh/data/lol-v2/LOL-v2/Real_captured/Test/ \
--referance_val /path/to/high_quality_val_data --lr 1e-5 \
--light_patch 64 --loss_weights [1, 0.1, 0.1, 0.5]



nohup env CUDA_VISIBLE_DEVICES=6 python main.py --save_folder weights/LOLv2_5/ --logroot logs/log_lolv2_5/ \
--data_train /data_nvme/zhh/data/lol-v2/LOL-v2/Real_captured/Train/Low/ \
--data_val /data_nvme/zhh/data/lol-v2/LOL-v2/Real_captured/Test/Low/ \
--label_dir /data_nvme/zhh/data/lol-v2/LOL-v2/Real_captured/Test/Normal/ \
--light_patch 64 \
--lr 5e-6 >train_LOLv2_5.log 2>&1 &

#合成数据集
nohup env CUDA_VISIBLE_DEVICES=6 python main.py --save_folder weights/U3DShsv/ --logroot logs/U3DShsv/ \
--data_train /home/zhh/LEDNet/LEDNet/U3Dtestlexp_hsv/testA \
--data_val /home/zhh/LEDNet/LEDNet/U3Dtestl/testA/ \
--label_dir /data_nvme/zhh/data/U3D/U3D/light/low_stest/ \
--light_patch 64 \
--lr 5e-6 >train_U3DS.log 2>&1 &
#这是跟老师汇报后的那一版
nohup env CUDA_VISIBLE_DEVICES=6 python main.py --save_folder weights/myU3D1/ --logroot logs/myU3D1/ \
--data_train /data_nvme/zhh/data/myU3D/train/low/ \
--data_val /data_nvme/zhh/data/myU3D/test/low/ \
--label_dir /data_nvme/zhh/data/myU3D/test/high/ \
--light_patch 64 \
--lr 5e-6 >train_myU3D1.log 2>&1 &

#下面是断点继续训
nohup env CUDA_VISIBLE_DEVICES=6 python main.py --save_folder weights/myU3D2/ --logroot logs/myU3D2/ \
--data_train /data_nvme/zhh/data/myU3D/train/low/ \
--data_val /data_nvme/zhh/data/myU3D/test/low/ \
--label_dir /data_nvme/zhh/data/myU3D/test/high/ \
--light_patch 64 \
--resume \
--resume_path /home/zhh/ULE_noise/unsupervised-light-enhance-ICLR2025/weights/myU3D1/fortrain/epoch_66_full.pth \
--lr 5e-6 >train_myU3D2.log 2>&1 &

nohup env CUDA_VISIBLE_DEVICES=5 python main.py --save_folder weights/myU3D3/ --logroot logs/myU3D3/ \
--data_train /data_nvme/zhh/data/myU3D/train/low/ \
--data_val /data_nvme/zhh/data/myU3D/test/low/ \
--label_dir /data_nvme/zhh/data/myU3D/test/high/ \
--light_patch 64 \
--resume \
--resume_path /home/zhh/ULE_noise/unsupervised-light-enhance-ICLR2025/weights/myU3D2/fortrain/epoch_86_full.pth \
--lr 5e-6 >train_myU3D3.log 2>&1 &


nohup env CUDA_VISIBLE_DEVICES=6 python main.py --save_folder weights/myU3D1/ --logroot logs/myU3D1/ \
--data_train /home/zhh/myU3D/train/low/ \
--data_val /home/zhh/myU3D/test/low/ \
--label_dir /home/zhh/myU3D/test/high/ \
--light_patch 64 \
--lr 5e-6 >train_myU3D1.log 2>&1 &

nohup env CUDA_VISIBLE_DEVICES=6 python main.py --save_folder weights/LOL/ --logroot logs/log_lol/ \
--data_train /data_nvme/zhh/data/LOL/our485/low/ \
--data_val /data_nvme/zhh/data/LOL/eval15/low/ \
--label_dir /data_nvme/zhh/data/LOL/eval15/high/ \
--light_patch 64 \
--lr 5e-6 >train_LOL.log 2>&1 &

#试试在UAV数据集上训练
nohup env CUDA_VISIBLE_DEVICES=6 python main2.py --save_folder weights/U3D/ --logroot logs/log_U3D_1/ \
--data_train /data_nvme/zhh/data/U3D/U3D/lowlight/train/ \
--data_val /data_nvme/zhh/data/U3D/U3D/lowlight/test/ \
--lr 5e-6 >train_U3D.log 2>&1 &

nohup env CUDA_VISIBLE_DEVICES=6 python main1.py --save_folder weights/NATlight/ --logroot logs/NATlight/ \
--data_train /data_nvme/zhh/data/NAT_light/NAT2021-light/NAT2021 \
--data_val /data_nvme/zhh/data/NAT2021/select_test \
--light_patch 64 \
--lr 5e-6 >train_NATlight.log 2>&1 &



tensorboard --logdir='/home/zhh/ULE_noise/unsupervised-light-enhance-ICLR2025/logs' --port=6033


--data_test /data_nvme/zhh/data/NAT2021/test \
--dataset NAT_L \
#NAT2021L
CUDA_VISIBLE_DEVICES=6 python eval1.py \
--data_test /data_nvme/zhh/data/NAT2021/test \
--dataset NAT_L \
--model /home/zhh/ULE_noise/unsupervised-light-enhance-ICLR2025/weights/U3D3/epoch_26.pth \
--output_folder /data_nvme/zhh/data/UAVDark135/ULEN 
#lol
--data_test /data_nvme/zhh/data/LOL/our485/low \
--model /home/zhh/ULE_noise/unsupervised-light-enhance-ICLR2025/LOLv1_test.pth \
--output_folder /data_nvme/zhh/data/LOL/result_l 

CUDA_VISIBLE_DEVICES=5 python eval.py \
--data_test /home/zhh/img2img/img2img-turbo/test/test3 \
--model /home/zhh/ULE_noise/unsupervised-light-enhance-ICLR2025/weights/U3D3/epoch_37.pth \
--output_folder /home/zhh/ULE_noise/unsupervised-light-enhance-ICLR2025/resulttest3

CUDA_VISIBLE_DEVICES=6 python eval.py \
--data_test /home/zhh/LEDNet/LEDNet/U3Dtestlexp_hsv/testA \
--model /home/zhh/ULE_noise/unsupervised-light-enhance-ICLR2025/weights/U3DShsv/epoch_97.pth \
--output_folder /home/zhh/ULE_noise/unsupervised-light-enhance-ICLR2025/U3DtestS_U3DShsv

#lol 
"""这里为什么我选了第14轮？"""
CUDA_VISIBLE_DEVICES=4 python eval.py \
--data_test /home/zhh/ULE_noise/unsupervised-light-enhance-ICLR2025/result \
--model /home/zhh/ULE_noise/unsupervised-light-enhance-ICLR2025/weights/U3D3/epoch_77.pth \
--output_folder /home/zhh/ULE_noise/unsupervised-light-enhance-ICLR2025/result
#NAT2021
CUDA_VISIBLE_DEVICES=6 python eval.py \
--data_test /home/zhh/ULE_noise/test \
--model /home/zhh/ULE_noise/unsupervised-light-enhance-ICLR2025/weights/NATlight/epoch_44.pth \
--output_folder /home/zhh/ULE_noise/test1 

CUDA_VISIBLE_DEVICES=6 python eval.py \
--data_test /data_nvme/zhh/data/NAT2021/test/NAT2021/data_seq/N01005 \
--model /home/zhh/ULE_noise/unsupervised-light-enhance-ICLR2025/weights/NATlight/epoch_44.pth \
--output_folder /data_nvme/zhh/data/NAT2021/test/NAT2021/N01005

CUDA_VISIBLE_DEVICES=6 python measure1.py 
CUDA_VISIBLE_DEVICES=6 python measure.py 




CUDA_VISIBLE_DEVICES=6 python eval.py \
--data_test /data_nvme/zhh/data/UAVDark135/UAVDark135/data_seq/bus2 \
--model /home/zhh/ULE_noise/unsupervised-light-enhance-ICLR2025/weights/U3DS/epoch_77.pth \
--output_folder /data_nvme/zhh/data/UAVDark135/UAVDark135/ULEN/







