import json
import os
import numpy as np

from PIL import Image
from tqdm import tqdm
from glob import glob

from .dataset import Dataset
from .video import Video


def ca(dataset_root):
    
    path=dataset_root
    
    name_list=os.listdir(path+'/data_seq')
    name_list.sort()
    
    b=[]
    for i in range(len(name_list)):
        b.append(name_list[i])
    c=[]
    
    for jj in range(len(name_list)):
        imgs=path+'/data_seq/'+str(name_list[jj])
        txt=path+'/anno/'+str(name_list[jj])+'.txt'
        bbox=[]
        f = open(txt)
        file= f.readlines()
        li=os.listdir(imgs)
        li.sort()
        for ii in range(len(file)):
            try:
                li[ii]=name_list[jj]+'/'+li[ii]
            except:
                a=1
    
            line = file[ii].strip('\n').split(',')
            
            try:
                line[0]=int(line[0])
            except:
                line[0]=float(line[0])
            try:
                line[1]=int(line[1])
            except:
                line[1]=float(line[1])
            try:
                line[2]=int(line[2])
            except:
                line[2]=float(line[2])
            try:
                line[3]=int(line[3])
            except:
                line[3]=float(line[3])
            bbox.append(line)
            
        if len(bbox)!=len(li):
            print (jj)
        f.close()
        c.append({'attr':[],'gt_rect':bbox,'img_names':li,'init_rect':bbox[0],'video_dir':name_list[jj]})
        
    d=dict(zip(b,c))

    return d

class UAVVideo(Video):
    """
    Args:
        name: video name
        root: dataset root
        video_dir: video directory
        init_rect: init rectangle
        img_names: image names
        gt_rect: groundtruth rectangle
        attr: attribute of video
    """
    def __init__(self, name, root, video_dir, init_rect, img_names,
            gt_rect, attr, load_img=False):
        super(UAVVideo, self).__init__(name, root, video_dir,
                init_rect, img_names, gt_rect, attr, load_img)


class UAVDARK70Dataset(Dataset):#用来加载数据集视频序列的函数，将视频帧和标注都按照顺序排列好
    """
    Args:
        name: dataset name, should be 'UAV123', 'UAV20L'
        dataset_root: dataset root
        load_img: wether to load all imgs
    """
    def __init__(self, name, dataset_root, load_img=False):
        super(UAVDARK70Dataset, self).__init__(name, dataset_root)
        #dataset_root = dataset_root + '/UAVDark70'
        dataset_root = os.path.join(dataset_root, name)
        meta_data = ca(dataset_root)#生成数据集字典 
        dataset_root = dataset_root + '/data_seq'
        # load videos
        pbar = tqdm(meta_data.keys(), desc='loading '+name, ncols=100)#展示加载过程，
        self.videos = {}
        for video in pbar:
            pbar.set_postfix_str(video)# 更新进度条的后缀显示当前正在加载的视频名称
            self.videos[video] = UAVVideo(video,#用类的形式保存视频数据
                                          dataset_root,
                                          meta_data[video]['video_dir'],
                                          meta_data[video]['init_rect'],
                                          meta_data[video]['img_names'],
                                          meta_data[video]['gt_rect'],
                                          meta_data[video]['attr'])

        # set attr
        attr = []
        for x in self.videos.values():#一个包含所有视频信息的（dict_values）对象
            attr += x.attr
        attr = set(attr)# 去重，得到所有唯一的属性标签
        self.attr = {}
        self.attr['ALL'] = list(self.videos.keys())#所有名字
        for x in attr:
            self.attr[x] = []
        for k, v in self.videos.items():
            for attr_ in v.attr:
                self.attr[attr_].append(k)

