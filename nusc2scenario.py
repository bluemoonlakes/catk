import numpy as np
import os
import pickle
import torch
from waymo_open_dataset.protos import scenario_pb2
from google.protobuf import text_format
from pyquaternion import Quaternion
from tqdm import tqdm
import json

# 时间步配置（2Hz帧率）
PAST_FRAMES = 2  # 历史帧数（1秒）
FUTURE_FRAMES = 16  # 未来帧数（8秒）
TOTAL_FRAMES = PAST_FRAMES + 1 + FUTURE_FRAMES  # 19帧（当前帧+历史+未来）
CURRENT_INDEX = PAST_FRAMES  # 当前时间索引（在历史帧之后）
TIME_STEP = 0.5  # 每步0.5秒（2Hz）
TOTAL_TIME = TOTAL_FRAMES * TIME_STEP  # 总时间9.5秒

# NuScenes类别到Waymo对象类型的映射
NU_SCENE_TO_WAYMO_TYPE = {
    0: scenario_pb2.Track.ObjectType.TYPE_VEHICLE,  # 车辆
    1: scenario_pb2.Track.ObjectType.TYPE_PEDESTRIAN,  # 行人
    2: scenario_pb2.Track.ObjectType.TYPE_CYCLIST,  # 骑行者
    3: scenario_pb2.Track.ObjectType.TYPE_OTHER  # 其他
}

# 使用 TYPE_UNKNOWN 作为默认值（如果存在），否则使用 TYPE_OTHER
if hasattr(scenario_pb2.Track.ObjectType, 'TYPE_UNKNOWN'):
    DEFAULT_OBJECT_TYPE = scenario_pb2.Track.ObjectType.TYPE_UNKNOWN
else:
    DEFAULT_OBJECT_TYPE = scenario_pb2.Track.ObjectType.TYPE_OTHER

def nuscenes_to_waymo_scenario(nusc_data, scenario_id):
    """
    将NuScenes数据转换为Waymo Scenario格式（19时间步，2Hz版本）
    
    参数:
        nusc_data: 预处理后的NuScenes数据字典
        scenario_id: 场景的唯一ID
        
    返回:
        scenario_pb2.Scenario 对象
    """
    # 创建Scenario对象
    scenario = scenario_pb2.Scenario()
    scenario.scenario_id = scenario_id
    
    # 设置时间信息 - 总共19步，每步0.5秒
    timestamps = np.arange(0, TOTAL_TIME, TIME_STEP)
    scenario.timestamps_seconds.extend(timestamps)
    scenario.current_time_index = CURRENT_INDEX  # 当前时间索引（历史帧之后）
    
    # 获取代理数据
    agent_data = nusc_data['agent']
    num_agents = agent_data['num_nodes']
    
    # 获取位置数据（19步）
    positions = agent_data['position'].numpy()  # [num_agents, 19, 3]
    
    # 处理朝向数据
    headings = agent_data['heading'].numpy()  # [num_agents, 19]
    
    # 处理有效性掩码
    valid_mask = agent_data['valid_mask'].numpy()  # [num_agents, 19]
    
    # 处理速度数据
    velocities = agent_data['velocity'].numpy()  # [num_agents, 19, 2]
    
    agent_types = agent_data['type'].numpy()  # [num_agents]
    shapes = agent_data['shape'].numpy()  # [num_agents, 3]
    
    # 自车索引（AV）
    av_index = agent_data['av_index']
    
    # 创建轨迹数据
    for agent_idx in range(num_agents):
        track = scenario.tracks.add()
        
        # 设置对象ID
        track.id = agent_idx
        
        # 使用映射，如果没有找到则使用默认对象类型
        nusc_type = agent_types[agent_idx]
        if nusc_type in NU_SCENE_TO_WAYMO_TYPE:
            track.object_type = NU_SCENE_TO_WAYMO_TYPE[nusc_type]
        else:
            track.object_type = DEFAULT_OBJECT_TYPE
            print(f"Warning: Unknown agent type {nusc_type}, using default {DEFAULT_OBJECT_TYPE}")
        
        # 创建状态数据（总共19步）
        for step in range(TOTAL_FRAMES):
            # 位置和方向
            state=track.states.add()
            state.center_x = positions[agent_idx, step, 0]
            state.center_y = positions[agent_idx, step, 1]
            state.center_z = positions[agent_idx, step, 2] if positions.shape[-1] == 3 else 0.0
            state.heading = headings[agent_idx, step]
            
            # 尺寸（长宽高）
            state.length = shapes[agent_idx, 0]
            state.width = shapes[agent_idx, 1]
            state.height = shapes[agent_idx, 2]
            
            # 速度（从velocity数据获取）
            state.velocity_x = velocities[agent_idx, step, 0]
            state.velocity_y = velocities[agent_idx, step, 1]
            
            state.valid = valid_mask[agent_idx, step]
    
    # 设置自车索引
    scenario.sdc_track_index = av_index
    
    # 设置需要预测的轨迹（所有非自车代理）
    for agent_idx in range(num_agents):
        if agent_idx != av_index:
            track_to_predict = scenario.tracks_to_predict.add()
            track_to_predict.track_index = agent_idx
            
            # 使用正确的难度枚举值（直接使用整数）
            track_to_predict.difficulty = 1  # LEVEL_1
    
    # 提取地图特征（道路边缘）
    if 'map_save' in nusc_data and 'traj_pos' in nusc_data['map_save']:
        map_positions = nusc_data['map_save']['traj_pos'].numpy()
        
        for i in range(map_positions.shape[0]):
            map_feature = scenario.map_features.add()
            road_edge = map_feature.road_edge
            
            # 添加道路边缘点
            for point in map_positions[i]:
                map_point = road_edge.polyline.add()
                map_point.x = point[0]
                map_point.y = point[1]
                map_point.z = 0.0  # NuScenes是2D地图，z设为0
            
            # 设置道路边缘类型（直接使用整数）
            road_edge.type = 1  # ROAD_EDGE_BOUNDARY
    
    return scenario

def convert_nuscenes_dataset(input_dir, output_dir, split='val'):
    """
    转换整个NuScenes数据集为Waymo格式（19时间步，2Hz版本）
    
    参数:
        input_dir: NuScenes预处理数据目录
        output_dir: 输出目录（Waymo格式）
        split: 数据集分割（train/val）
    """
    # 确保输出目录存在
    os.makedirs(output_dir, exist_ok=True)
    
    # 获取所有文件
    data_dir = os.path.join(input_dir, split)
    files = [f for f in os.listdir(data_dir) if f.endswith('.pkl')]
    
    # 记录转换统计信息
    conversion_stats = {
        'total_files': len(files),
        'success': 0,
        'failed': 0,
        'errors': []
    }
    
    for file in tqdm(files, desc=f"Converting {split} data"):
        file_path = os.path.join(data_dir, file)
        
        try:
            # 加载NuScenes数据
            with open(file_path, 'rb') as f:
                nusc_data = pickle.load(f)
            
            # 转换场景
            scenario_id = nusc_data['scenario_id']
            scenario = nuscenes_to_waymo_scenario(nusc_data, scenario_id)
            
            # 保存为pickle文件
            output_path = os.path.join(output_dir, f"{scenario_id}.pkl")
            with open(output_path, 'wb') as f:
                pickle.dump(scenario, f)
            
            conversion_stats['success'] += 1
        except Exception as e:
            conversion_stats['failed'] += 1
            conversion_stats['errors'].append({
                'file': file,
                'error': str(e)
            })
            print(f"Error converting file {file}: {str(e)}")
    
    # 打印转换统计信息
    print("\nConversion Summary:")
    print(f"Total files: {conversion_stats['total_files']}")
    print(f"Successfully converted: {conversion_stats['success']}")
    print(f"Failed: {conversion_stats['failed']}")
    
    if conversion_stats['failed'] > 0:
        print("\nFailed files:")
        for error in conversion_stats['errors']:
            print(f"- {error['file']}: {error['error']}")
    
    return conversion_stats
if __name__ == "__main__":
    # 配置路径
    nuscenes_preprocessed_dir = '/inspire/hdd/project/wuliqifa/chenxinyan-240108120066/lizeyu/catk/data_size1'
    waymo_output_dir = '/inspire/hdd/project/wuliqifa/chenxinyan-240108120066/lizeyu/catk/data_size1/scenario'
    
    # 转换验证集
    stats = convert_nuscenes_dataset(
        input_dir=nuscenes_preprocessed_dir,
        output_dir=os.path.join(waymo_output_dir, 'validation'),
        split='val'
    )
    
    # 保存转换统计
    stats_path = os.path.join(waymo_output_dir, 'conversion_stats.json')
    with open(stats_path, 'w') as f:
        json.dump(stats, f, indent=2)