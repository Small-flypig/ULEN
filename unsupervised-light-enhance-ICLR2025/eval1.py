import os
#os.environ['CUDA_VISIBLE_DEVICES'] = '5'
import time
import argparse
#from thop import profile
#from net.net import net
from net.lformer import net
from data import get_eval_set
from torchvision import transforms
from torch.utils.data import DataLoader
from utils import *
from torchsummary import summary
from datasets import DatasetFactory
#用来dubug的代码 加到你的程序前面        
import debugpy
debugpy.listen(5683)
print('wait debugger')
debugpy.wait_for_client()
print("Debugger Attached")
#python eval.py --data_test /data2/lhq/dataset/pair_lie_dataset/PairLIE-testing-dataset/MEF --output_folder /data2/lhq/PairLIE/results/MEF

parser = argparse.ArgumentParser(description='PairLIE')
parser.add_argument('--testBatchSize', type=int, default=1, help='testing batch size')
parser.add_argument('--gpu_mode', type=bool, default=True)
parser.add_argument('--threads', type=int, default=0, help='number of threads for data loader to use')
parser.add_argument('--rgb_range', type=int, default=1, help='maximum value of RGB')
# parser.add_argument('--data_test', type=str, default='../dataset/LIE/LOL-test/raw')
# parser.add_argument('--data_test', type=str, default='../dataset/LIE/SICE-test/image')
parser.add_argument('--data_test', type=str, default='/data_nvme/zhh/data/lol-v2/LOL-v2/Real_captured/Test/Low')
parser.add_argument('--dataset', '-d', type=str, default='NAT_L',  # UAVDark70, NAT_L NAT UAVDark135
                    help='dataset name') 
parser.add_argument('--model', default='./weights/LOLv2/epoch_27.pth', help='Pretrained base model')  
parser.add_argument('--output_folder', type=str, default='/data_nvme/zhh/data/lol-v2/LOL-v2/Real_captured/result')
opt = parser.parse_args()



def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
print('===> Loading datasets')

# test_set = get_eval_set(opt.data_test)
# testing_data_loader = DataLoader(dataset=test_set, num_workers=opt.threads, batch_size=1, shuffle=False)

#===================================
# create dataset
dataset = DatasetFactory.create_dataset(name=opt.dataset,
                                        dataset_root=opt.data_test,
                                        load_img=False)

#===================================

print('===> Building model')
model = net().cuda()
model.load_state_dict(torch.load(opt.model, map_location=lambda storage, loc: storage))
print('Pre-trained model is loaded.')


def eval():
    torch.set_grad_enabled(False)
    model.eval()
    print(count_parameters(model))
    print('\nEvaluation:')

 
    for v_idx, video in enumerate(dataset):
        video_name = video.name   # 和 test.py 一样，每个 video 有一个 name 属性 :contentReference[oaicite:2]{index=2}
        print(f'\nProcessing video: {video_name}')

        # 为当前视频建立输出目录：output_folder/video_name/{L,R,I,D}
        video_out_dir = os.path.join(opt.output_folder, video_name)
        for sub in ['L', 'R', 'I', 'D']:
            os.makedirs(os.path.join(video_out_dir, sub), exist_ok=True)

        for idx, (img, gt_bbox) in enumerate(video):#这里面有些变量用不到
            
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)#这里这个对吗？到底是不是BGR

            input_tensor = transforms.ToTensor()(img_rgb).unsqueeze(0).cuda()

            # with torch.no_grad():
            #     input, name = img[0], img[1]
            # #input = gamma_correction(input)
            # input = input.cuda()
            # print(name)

            with torch.no_grad():
                #print(input)
                # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                # input = input.to(device)
                L, _, R, X, I = model(input_tensor)
                D = input_tensor- X
                I = torch.clamp(I, 0, 1)
                R = torch.clamp(R, 0, 1)
                L = torch.clamp(L, 0, 1)       
                #I = torch.pow(L,1.2) * R  # default=0.2, LOL=0.14.
                # flops, params = profile(model, (input,))
                # print('flops: ', flops, 'params: ', params)               

            #L = L.cpu()
            #R = R.cpu()
            I = I.cpu()
            #D = D.cpu()        

            #L_img = transforms.ToPILImage()(L.squeeze(0))
            #R_img = transforms.ToPILImage()(R.squeeze(0))
            I_img = transforms.ToPILImage()(I.squeeze(0))                 
            #D_img = transforms.ToPILImage()(D.squeeze(0))

            try:
                frame_base = os.path.basename(video.img_names[idx])
            except AttributeError:
                # 如果 Video 类没有暴露 img_names，就退而求其次用 idx 命名
                frame_base = f'{idx:06d}.png'

            # 保存到：output_folder/video_name/L/000001.jpg 等
            #L_img.save(os.path.join(video_out_dir, 'L', frame_base))
            #R_img.save(os.path.join(video_out_dir, 'R', frame_base))
            I_img.save(os.path.join(video_out_dir, 'I', frame_base))
            #D_img.save(os.path.join(video_out_dir, 'D', frame_base))


    torch.set_grad_enabled(True)
# def eval():
#     torch.set_grad_enabled(False)
#     model.eval()
#     print(count_parameters(model))
#     print('\nEvaluation:')
#     for batch in testing_data_loader:
#         with torch.no_grad():
#             input, name = batch[0], batch[1]
#         #input = gamma_correction(input)
#         input = input.cuda()
#         print(name)

#         with torch.no_grad():
#             #print(input)
#             # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#             # input = input.to(device)
#             L, _, R, X ,I= model(input)
#             D = input- X
#             I = torch.clamp(I, 0, 1)
#             R = torch.clamp(R, 0, 1)
#             L = torch.clamp(L, 0, 1)       
#             #I = torch.pow(L,1.2) * R  # default=0.2, LOL=0.14.
#             # flops, params = profile(model, (input,))
#             # print('flops: ', flops, 'params: ', params)

#         if not os.path.exists(opt.output_folder):
#             os.mkdir(opt.output_folder)
#             # os.mkdir(opt.output_folder + '/L/')
#             # os.mkdir(opt.output_folder + '/R/')
#             # os.mkdir(opt.output_folder + '/I/')  
#             # os.mkdir(opt.output_folder + '/D/')
#         # 再分别保证子目录存在
#         for sub in ['L', 'R', 'I', 'D']:
#             subdir = os.path.join(opt.output_folder, sub)
#             if not os.path.exists(subdir):
#                 os.mkdir(subdir)                       

#         L = L.cpu()
#         R = R.cpu()
#         I = I.cpu()
#         D = D.cpu()        

#         L_img = transforms.ToPILImage()(L.squeeze(0))
#         R_img = transforms.ToPILImage()(R.squeeze(0))
#         I_img = transforms.ToPILImage()(I.squeeze(0))                 
#         D_img = transforms.ToPILImage()(D.squeeze(0))

#         L_img.save(opt.output_folder + '/L/' + name[0])
#         R_img.save(opt.output_folder + '/R/' + name[0])
#         I_img.save(opt.output_folder + '/I/' + name[0])  
#         D_img.save(opt.output_folder + '/D/' + name[0])                       

#     torch.set_grad_enabled(True)

eval()


