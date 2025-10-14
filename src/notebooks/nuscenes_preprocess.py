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
from typing import Any, Dict
import torch
from scipy.interpolate import interp1d

nusc = NuScenes(version='v1.0-trainval',dataroot='/inspire/hdd/project/wuliqifa/public/nuscenes')

def _interplating_polyline(polylines, distance=0.5, split_distace=5): 
    # Calculate the cumulative distance along the path, up-sample the polyline to 0.5 meter
    dist_along_path_list = []
    polylines_list = []
    euclidean_dists = np.linalg.norm(polylines[1:, :2] - polylines[:-1, :2], axis=-1)
    euclidean_dists = np.concatenate([[0], euclidean_dists])
    breakpoints = np.where(euclidean_dists > 50)[0]
    breakpoints = np.concatenate([[0], breakpoints, [polylines.shape[0]]])
    for i in range(1, breakpoints.shape[0]):
        start = breakpoints[i - 1]
        end = breakpoints[i]
        dist_along_path_list.append(
            np.cumsum(euclidean_dists[start:end]) - euclidean_dists[start]
        ) #累计距离list
        polylines_list.append(polylines[start:end]) #折线段list

    multi_polylines_list = []
    for idx in range(len(dist_along_path_list)):
        if len(dist_along_path_list[idx]) < 2:
            continue
        dist_along_path = dist_along_path_list[idx]
        polylines_cur = polylines_list[idx]
        # Create interpolation functions for x and y coordinates
        fxy = interp1d(dist_along_path, polylines_cur, axis=0)

        # Create an array of distances at which to interpolate
        new_dist_along_path = np.arange(0, dist_along_path[-1], distance)
        new_dist_along_path = np.concatenate(
            [new_dist_along_path, dist_along_path[[-1]]]
        )

        # Combine the new x and y coordinates into a single array
        new_polylines = fxy(new_dist_along_path)
        polyline_size = int(split_distace / distance)
        if new_polylines.shape[0] >= (polyline_size + 1):
            padding_size = (
                new_polylines.shape[0] - (polyline_size + 1)
            ) % polyline_size
            final_index = (
                new_polylines.shape[0] - (polyline_size + 1)
            ) // polyline_size + 1
        else:
            padding_size = new_polylines.shape[0]
            final_index = 0
        multi_polylines = None
        new_polylines = torch.from_numpy(new_polylines)
        new_heading = torch.atan2(
            new_polylines[1:, 1] - new_polylines[:-1, 1],
            new_polylines[1:, 0] - new_polylines[:-1, 0],
        )
        new_heading = torch.cat([new_heading, new_heading[-1:]], -1)[..., None]
        new_polylines = torch.cat([new_polylines, new_heading], -1)
        if new_polylines.shape[0] >= (polyline_size + 1):
            multi_polylines = new_polylines.unfold(
                dimension=0, size=polyline_size + 1, step=polyline_size
            )
            multi_polylines = multi_polylines.transpose(1, 2)
            multi_polylines = multi_polylines[:, ::5, :]
        if padding_size >= 3:
            last_polyline = new_polylines[final_index * polyline_size :]
            last_polyline = last_polyline[
                torch.linspace(0, last_polyline.shape[0] - 1, steps=3).long()
            ]
            if multi_polylines is not None:
                multi_polylines = torch.cat(
                    [multi_polylines, last_polyline.unsqueeze(0)], dim=0
                )
            else:
                multi_polylines = last_polyline.unsqueeze(0)
        if multi_polylines is None:
            continue
        multi_polylines_list.append(multi_polylines)
    if len(multi_polylines_list) > 0:
        multi_polylines_list = torch.cat(multi_polylines_list, dim=0).to(torch.float32)
    else:
        multi_polylines_list = None
    return multi_polylines_list

MAPS = ['boston-seaport', 'singapore-hollandvillage', 'singapore-onenorth', 'singapore-queenstown']
nusc_maps = {}
map_explorer = {}
for loc in MAPS:
    nusc_maps[loc] = NuScenesMap(dataroot='/inspire/hdd/project/wuliqifa/public/nuscenes', map_name=loc)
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

out_dir = '/inspire/hdd/project/wuliqifa/chenxinyan-240108120066/lizeyu/catk/data/nuscenes_final'

past_frame = 2
future_frame = 16
frames = past_frame + future_frame + 2

data = []
#输入为一个sample，函数先讲该sample对应scene的所有sample取出来，再取出对应的ann和data
def data_filter(data):
    cur_index=0
    for i in range (data['agent']['position'].size(0)):
        if not data['agent']['valid_mask'][cur_index][2]:
            valid_mask = data['agent']['valid_mask']  # [n_agent,n_step]
            indices = torch.arange(valid_mask.size(0)) != cur_index
            data['agent']['valid_mask'] = data['agent']['valid_mask'][indices]
            data['agent']['role']= data['agent']['role'][indices]
            data['agent']['id']= data['agent']['id'][indices]
            data['agent']['type']= data['agent']['type'][indices]
            data['agent']['position']= data['agent']['position'][indices]
            data['agent']['heading']= data['agent']['heading'][indices]
            data['agent']['velocity']= data['agent']['velocity'][indices]
            data['agent']['shape']= data['agent']['shape'][indices]
            data['agent']['num_nodes']-=1
            cur_index-=1
        cur_index+=1
    return data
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
    p_sample = cur_sample.copy()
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
    shape = np.zeros((len(agent_list)+1,3))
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
            shape[idx]=ann_data['size']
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
    role = np.zeros((len(agent_list)+1, 3), dtype=bool)
    role[-1, 0] = True
    role[:-1, 2] = True
    sample_data['agent'] ={}
    sample_data['agent']['num_nodes']=len(agent_list)+1
    sample_data['agent']['type'] = torch.tensor(agent_type_list)
    sample_data['agent']['valid_mask'] = torch.tensor(mask[:,1:])
    sample_data['agent']['predict_mask'] = mask[:,1:].copy()
    sample_data['agent']['predict_mask'][:, 0:past_frame+1] = False
    sample_data['agent']['predict_mask']=torch.tensor(sample_data['agent']['predict_mask'])
    sample_data['agent']['position'] = torch.tensor(position[:,1:],dtype=torch.float32)
    sample_data['agent']['heading'] = torch.tensor(heading[:,1:],dtype=torch.float32)
    sample_data['agent']['timestamp'] = torch.tensor(timestamps[1:])
    sample_data['agent']['velocity'] = torch.tensor(velocity,dtype=torch.float32)
    sample_data['agent']['id'] = torch.arange(len(agent_list)+1)
    sample_data['agent']['role'] = torch.tensor(role)
    sample_data['agent']['shape'] = torch.tensor(shape,dtype=torch.float32)
    select_mask = np.linalg.norm((position[:,1] - position[:,-1]),axis=-1) > 2 & mask[:,1:].all(axis=-1)
    sample_data['agent']['category'] = np.where(select_mask,3, 1)
    sample_data['agent']['category'] = torch.tensor(sample_data['agent']['category'])
    #agent preproess

    map_location = nusc.get('log', nusc.get('scene', cur_sample['scene_token'])['log_token'])['location']
    valid_positon = position[:,1:][mask[:,1:],0:2]
    center = (valid_positon.max(axis=0) + valid_positon.min(axis=0)) / 2
    angle = [1,0,0,0]
    patch_size = (valid_positon.max(axis=0) - valid_positon.min(axis=0)) + 100

    vector_map = VectorizedLocalMap(nusc_maps[map_location], map_explorer[map_location], patch_size, local=False)
    map_anns = vector_map.gen_vectorized_samples(center, angle)
    # 初始化字典
    sample_data['map_save'] = {}
    sample_data['pt_token'] = {}
 
    split_polyline_pos = []
    split_polyline_theta = []
    split_polyline_type = []
    split_polygon_type = []
    split_light_type = []

    for k, v in map_anns.items():
        for i in range(len(v)):
            split_polyline = _interplating_polyline(v[i])
            if split_polyline is None:
                continue
            split_polyline_pos.append(split_polyline[..., :2])
            split_polyline_theta.append(split_polyline[..., 2, 0])
            
            if k == 'divider':
                type_tensor = torch.tensor([0], dtype=torch.long).repeat(split_polyline.shape[0])
                split_polyline_type.append(type_tensor)
                split_polygon_type.append(type_tensor.clone())
            elif k == 'ped_crossing':
                type_tensor = torch.tensor([1], dtype=torch.long).repeat(split_polyline.shape[0])
                split_polyline_type.append(type_tensor)
                split_polygon_type.append(type_tensor.clone())
            elif k == 'boundary':
                type_tensor = torch.tensor([2], dtype=torch.long).repeat(split_polyline.shape[0])
                split_polyline_type.append(type_tensor)
                split_polygon_type.append(type_tensor.clone())
            elif k == 'centerline':
                type_tensor = torch.tensor([3], dtype=torch.long).repeat(split_polyline.shape[0])
                split_polyline_type.append(type_tensor)
                split_polygon_type.append(type_tensor.clone())

    if len(split_polyline_pos) == 0: 
        sample_data["map_save"] = {
            "traj_pos": torch.zeros([1, 3, 2], dtype=torch.float32) + 6e4,
            "traj_theta": torch.zeros([1], dtype=torch.float32),
        }
        sample_data["pt_token"] = {
            "type": torch.tensor([0], dtype=torch.long),
            "pl_type": torch.tensor([0], dtype=torch.long),
            "light_type": torch.tensor([0], dtype=torch.uint8),
            "num_nodes": 1,
        }
    else:
        # 连接位置和方向张量
        split_polyline_pos = torch.cat(split_polyline_pos, dim=0)
        split_polyline_theta = torch.cat(split_polyline_theta, dim=0)
        split_light_type = torch.zeros(split_polyline_pos.shape[0], dtype=torch.float32)
        
        sample_data['map_save']['traj_pos'] = split_polyline_pos
        sample_data['map_save']['traj_theta'] = split_polyline_theta
        
        # 关键：连接类型张量
        if split_polyline_type:
            sample_data['pt_token']['type'] = torch.cat(split_polyline_type, dim=0)
            sample_data['pt_token']['pl_type'] = torch.cat(split_polygon_type, dim=0)
        else:
            sample_data['pt_token']['type'] = torch.zeros(0, dtype=torch.long)
            sample_data['pt_token']['pl_type'] = torch.zeros(0, dtype=torch.long)
        
        sample_data['pt_token']['light_type'] = split_light_type
        sample_data['pt_token']['num_nodes'] = split_polyline_pos.shape[0]
    sample_data['scenario_id'] = cur_sample['token']
    sample_data=data_filter(sample_data)
    sample_data['agent']['av_index'] = sample_data['agent']['position'].szie(0)-1
    #map preprocess

    os.makedirs(os.path.join(out_dir, split), exist_ok=True)
    with open(os.path.join(out_dir, split,cur_sample['token']+'.pkl'), 'wb') as f:
        pickle.dump(sample_data, f)
    return sample_data

def process(samples, split):#并行处理八个样本
    samples_to_process = samples
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
        futures = [executor.submit(preprocess_sample, sample, split) for sample in samples_to_process]

        # 使用 tqdm 显示进度条
        for future in tqdm(concurrent.futures.as_completed(futures), total=len(samples_to_process)):
            try:
                future.result()
            except Exception as e:
                print(f"Error in future: {e}")
                traceback.print_exc()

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
    process(train_samples,'train')
    process(val_samples, 'val')