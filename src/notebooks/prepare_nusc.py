from nuscenes import NuScenes
from nuscenes.eval.prediction.splits import get_prediction_challenge_split
import os
import numpy as np
import copy
from tqdm import tqdm
from pyquaternion import Quaternion
import pickle
from nuscenes_map_utils import  CNuScenesMapExplorer, VectorizedLocalMap
from nuscenes.map_expansion.map_api import NuScenesMap
import concurrent.futures
from nuscenes.utils import splits

nusc = NuScenes(version='v1.0-trainval',dataroot='/data0/datasets/nuscenes')


MAPS = ['boston-seaport', 'singapore-hollandvillage', 'singapore-onenorth', 'singapore-queenstown']
nusc_maps = {}
map_explorer = {}
for loc in MAPS:
    nusc_maps[loc] = NuScenesMap(dataroot='/data0/datasets/nuscenes', map_name=loc)
    map_explorer[loc] = CNuScenesMapExplorer(nusc_maps[loc])

name_mapping = {
"vehicle.bus.bendy":0,
"vehicle.bus.rigid":0,
"vehicle.car":0,
"vehicle.construction":0,
"vehicle.emergency.ambulance":0,
"vehicle.emergency.police":0,
"vehicle.trailer":0,
"vehicle.truck":0,
"human.pedestrian.adult":1,
"human.pedestrian.child":1,
"human.pedestrian.construction_worker":1,
"human.pedestrian.personal_mobility":1,
"human.pedestrian.police_officer":1,
"human.pedestrian.stroller":1,
"human.pedestrian.wheelchair":1,
"vehicle.bicycle":2, 
"vehicle.motorcycle":2,
}

out_dir = '/data1/lqf/MMSim++/MMSim/data/nuscenes_processed'

past_frame = 2
future_frame = 16
frames = past_frame + future_frame + 2

data = []
#输入为一个sample，函数先讲该sample对应scene的所有sample取出来，再取出对应的ann和data
def preprocess_sample(cur_sample,split='train'):#cur_sample为当前时间的sample
    sample_data = {}
    past_samples = []
    future_samples = []
    p_sample = cur_sample.copy()

    for i in range(past_frame+1):# 把前面的都加入past_samples
        if p_sample['prev'] != '': #有前一个
            p_sample = nusc.get('sample',p_sample['prev']) #得到前一个sample
            past_samples.append(p_sample) #加入list
        else:
            past_samples.append(None)
    past_samples = past_samples[::-1]#倒序
    for i in range(future_frame):#未来的加入future_samples
        if p_sample['next'] != '':
            p_sample = nusc.get('sample',p_sample['next'])
            future_samples.append(p_sample)
        else:
            future_samples.append(None)
    all_samples = past_samples + [cur_sample] + future_samples #提取20s（一个sence）中全部samples
    
    agent_type_set = set()# instance_token与category的集合
    for sample in all_samples:
        if sample is not None:
            for ann in sample['anns']: #列举出anns的token并获取
                ann_data = nusc.get('sample_annotation', ann)
                if ann_data['category_name'] in name_mapping:
                    agent_type_set.add((ann_data['instance_token'],ann_data['category_name']))
    agent_list = [d[0] for d in agent_type_set] #收集全部instance
    agent_type_list = np.array([name_mapping[d[1]] for d in agent_type_set]+[0],dtype=np.int32)#为啥加0？
    position = np.zeros((len(agent_list)+1,frames, 3))
    heading = np.zeros((len(agent_list)+1,frames))
    
    agent_type = np.zeros((len(agent_list)+1), dtype=np.int32)
    mask = np.zeros((len(agent_list)+1,frames), dtype=bool)
    for j, sample in enumerate(all_samples):
        if sample is None:
            continue
        for ann_token in sample['anns']:#提取每一个sample的ann
            ann_data = nusc.get('sample_annotation', ann_token)
            if not ann_data['instance_token'] in agent_list:#ann中有上述没有的车辆则跳过不考虑（为啥会没有）
                continue
            idx = agent_list.index(ann_data['instance_token'])#在agent_list中获取该车辆的下标
            mask[idx, j] = True #说明第idx车的第j个时间戳有效
            position[idx, j] = ann_data['translation']#位置即为translation
            heading[idx, j] = Quaternion(ann_data['rotation']).yaw_pitch_roll[0]#偏向角可计算得出
        ego_pose =nusc.get('ego_pose', cur_sample['data']['LIDAR_TOP'])#data中为图像 LIDAR_TOP是啥
        mask[-1, j] = True#最后一行均有效
        position[-1, j] = ego_pose['translation']
        heading[-1, j] = Quaternion(ego_pose['rotation']).yaw_pitch_roll[0]
    
    timestamps = np.arange(frames,dtype=np.float64) - 1e6#初始为全负
    for i in range(frames):
        if all_samples[i] is not None:
            timestamps[i] = all_samples[i]['timestamp'] / 1e6#有效则覆盖
    dt = timestamps[1:] - timestamps[:-1]
    valid_mask_velocity = mask[:, 1:] & mask[:, :-1]  # 形状 [n_agents, n_timesteps-1]
    velocity = (position[:, 1:] - position[:, :-1]) / dt[:, np.newaxis, ]
    velocity = np.where(valid_mask_velocity[:, :,np.newaxis], velocity, 0)
    velocity = velocity[...,:2]
    sample_data['agent'] ={}
    sample_data['agent']['type'] = agent_type_list
    sample_data['agent']['valid_mask'] = mask[:,1:]
    sample_data['agent']['predict_mask'] = mask[:,1:].copy()
    sample_data['agent']['predict_mask'][:, 0:past_frame+1] = False
    sample_data['agent']['position'] = position[:,1:]
    sample_data['agent']['heading'] = heading[:,1:]
    sample_data['agent']['timestamp'] = timestamps[1:]
    sample_data['agent']['velocity'] = velocity
    sample_data['agent']['av_index'] = len(agent_list)
    sample_data['agent']['id'] = agent_list + ['ego']
    select_mask = np.linalg.norm((position[:,1] - position[:,-1]),axis=-1) > 2 & mask[:,1:].all(axis=-1)
    sample_data['agent']['category'] = np.where(select_mask,3, 1)
    
    map_location = nusc.get('log', nusc.get('scene', cur_sample['scene_token'])['log_token'])['location']#从log中提取对应的location(地区)
    valid_positon = sample_data['agent']['position'][sample_data['agent']['valid_mask'],0:2]
    center = (valid_positon.max(axis=0) + valid_positon.min(axis=0)) / 2
    angle = [1,0,0,0]
    patch_size = (valid_positon.max(axis=0) - valid_positon.min(axis=0)) + 100

    vector_map = VectorizedLocalMap(nusc_maps[map_location], map_explorer[map_location], patch_size, local=False)
    map_anns = vector_map.gen_vectorized_samples(center, angle)
    sample_data['map_polygon'] = map_anns
    sample_data['scenario_id'] = cur_sample['token']
    os.makedirs(os.path.join(out_dir, split), exist_ok=True)
    with open(os.path.join(out_dir, split,cur_sample['token']+'.pkl'), 'wb') as f:
        pickle.dump(sample_data, f)




def process(samples, split):#并行处理八个样本
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
        futures = [executor.submit(preprocess_sample, sample, split) for sample in samples]

        for future in concurrent.futures.as_completed(futures):
            try:
                future.result() 
            except Exception as e:
                print(f"Error in future: {e}")

if __name__ == "__main__":

    train_scenes_token = []
    val_scenes_token = []

    for scene in nusc.scene:
        if scene['name'] in splits.train:
            train_scenes_token.append(scene['token'])
        else:
            val_scenes_token.append(scene['token'])

    train_samples = []
    val_samples = []

    for sample in nusc.sample:
        if sample['scene_token'] in train_scenes_token:
            train_samples.append(sample)
        else:
            val_samples.append(sample)

    process(train_samples, 'train')
    process(val_samples, 'val')
