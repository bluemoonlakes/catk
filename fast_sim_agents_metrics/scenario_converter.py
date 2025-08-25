from dataclasses import dataclass
from typing import List, Optional, Dict, Any
import torch
from waymo_open_dataset.protos import scenario_pb2
from waymo_open_dataset.utils.sim_agents import submission_specs



def extract_gt_scenario(scenario: scenario_pb2.Scenario, device: int) -> Dict:
    # 时间参数定义
    HISTORY_FRAMES = 2    # 历史帧数
    CURRENT_FRAME = 1     # 当前帧
    FUTURE_FRAMES = 16    # 未来帧数
    TOTAL_FRAMES = HISTORY_FRAMES + CURRENT_FRAME + FUTURE_FRAMES  # 总帧数=19
    
    num_tracks = len(scenario.tracks)
    tracks = torch.zeros(num_tracks, TOTAL_FRAMES, 9, device=device)
    track_masks = torch.zeros(num_tracks, TOTAL_FRAMES, dtype=torch.bool, device=device)
    object_ids = torch.zeros(num_tracks, device=device)
    object_types = torch.zeros(num_tracks, device=device)
    
    # 在19帧序列中，当前帧的索引是2（索引0-1是历史，2是当前，3-18是未来）
    current_frame_idx = HISTORY_FRAMES  # =2
    
    # 提取轨迹数据（只取前19帧）
    for track_idx, track in enumerate(scenario.tracks):
        # 只处理前19个状态
        for state_idx in range(min(len(track.states), TOTAL_FRAMES)):
            state = track.states[state_idx]
            tracks[track_idx, state_idx, :] = torch.tensor([
                state.center_x,
                state.center_y,
                state.center_z,
                state.length,
                state.width,
                state.height,
                state.heading,
                state.velocity_x,
                state.velocity_y
            ], device=device)
            track_masks[track_idx, state_idx] = state.valid
            object_ids[track_idx] = track.id
            object_types[track_idx] = track.object_type
    
    # 尺寸复制：将当前帧（索引2）的尺寸复制到未来帧（索引3-18）
    if num_tracks > 0:  # 确保有轨迹
        tracks[:, current_frame_idx+1:, 3:6] = tracks[:, current_frame_idx, 3:6].unsqueeze(1)
    
    # 预测索引处理 - 修复 object_id 访问问题
    predict_index = set()
    if hasattr(scenario, 'sdc_track_index'):
        predict_index.add(scenario.sdc_track_index)
    
    # 安全访问 tracks_to_predict
    if hasattr(scenario, 'tracks_to_predict'):
        for required_prediction in scenario.tracks_to_predict:
            # 使用 track_index 而不是 object_id
            if hasattr(required_prediction, 'track_index'):
                predict_index.add(required_prediction.track_index)
    
    predict_index = torch.tensor(list(predict_index), device=device, dtype=torch.long)
    
    # 道路边界处理
    road_edges = []
    if hasattr(scenario, 'map_features'):
        for map_feature in scenario.map_features:
            if map_feature.HasField('road_edge'):
                polyline = []
                for point in map_feature.road_edge.polyline:
                    polyline.append([point.x, point.y, point.z])
                polyline = torch.tensor(polyline, device=device)
                road_edges.append(polyline)
    
    # 安全获取 sim_agent_ids
    sim_agent_ids = []
    if hasattr(scenario, 'tracks_to_predict'):
        for prediction in scenario.tracks_to_predict:
            # 优先使用 object_id，如果不存在则使用 track_index
            if hasattr(prediction, 'object_id') and prediction.object_id:
                sim_agent_ids.append(prediction.object_id)
            elif hasattr(prediction, 'track_index'):
                # 使用 track_index 作为回退方案
                sim_agent_ids.append(prediction.track_index)
    
    # 确保 sim_agent_ids 是唯一的
    sim_agent_ids = list(set(sim_agent_ids))
    
    # 获取 predict_agent_ids - 使用安全的索引访问
    predict_agent_ids = torch.tensor([], device=device, dtype=torch.long)
    if predict_index.numel() > 0:  # 确保有预测索引
        valid_indices = predict_index[predict_index < len(object_ids)]
        predict_agent_ids = torch.sort(object_ids[valid_indices])[0].int()
    
    # 只保留前19个时间戳
    timestamps = []
    if hasattr(scenario, 'timestamps_seconds'):
        timestamps = list(scenario.timestamps_seconds)[:TOTAL_FRAMES]
    
    return {
        'scenario_id': scenario.scenario_id if hasattr(scenario, 'scenario_id') else "",
        'timestamps_seconds': timestamps,
        'current_time_index': current_frame_idx,  # 当前帧索引=2
        'sdc_track_index': scenario.sdc_track_index if hasattr(scenario, 'sdc_track_index') else -1,
        'objects_of_interest': list(scenario.objects_of_interest) if hasattr(scenario, 'objects_of_interest') else [],
        'tracks': tracks,
        'track_masks': track_masks,
        'object_ids': object_ids.int(),
        'object_types': object_types,
        'road_edges': road_edges,
        'predict_index': predict_index.int(),
        'sim_agent_ids': torch.tensor(sim_agent_ids, device=device).int(),
        'predict_agent_ids': predict_agent_ids,
    }

# def extract_gt_scenario(scenario: scenario_pb2.Scenario, device: int) -> Dict: #只用了scenario中的tracks，sdc_track_index，tracks_to_predict，map_features，scenario_id，objects_of_interest，timestamps_seconds

#     num_tracks = len(scenario.tracks)
#     num_steps = 91
#     tracks = torch.zeros(num_tracks, num_steps, 9, device=device)
#     track_masks = torch.zeros(num_tracks, num_steps, dtype=torch.bool, device=device)
#     object_ids = torch.zeros(num_tracks, device=device)
#     object_types = torch.zeros(num_tracks, device=device)
#     predict_index = {scenario.sdc_track_index}
#     difficulty = []

#     for track_idx, track in enumerate(scenario.tracks):

#         for state_idx, state in enumerate(track.states):
#             tracks[track_idx, state_idx, :] = torch.tensor([
#                 state.center_x,
#                 state.center_y,
#                 state.center_z,
#                 state.length,
#                 state.width,
#                 state.height,
#                 state.heading,
#                 state.velocity_x,
#                 state.velocity_y
#             ], device=device)
#             track_masks[track_idx, state_idx] = state.valid
#             object_ids[track_idx] = track.id
#             object_types[track_idx] = track.object_type
#     tracks[:,submission_specs.CURRENT_TIME_INDEX+1:,3:6] = tracks[:,submission_specs.CURRENT_TIME_INDEX,3:6].unsqueeze(1)
        
#     for required_prediction in scenario.tracks_to_predict:
#         predict_index.add(required_prediction.track_index)
#         #difficulty.append(required_prediction.difficulty)

#     predict_index = torch.tensor(list(predict_index), device=device)
#     #difficulty = torch.tensor(difficulty, device=device)

#     road_edges =[]
#     for map_feature in scenario.map_features:
#         if map_feature.HasField('road_edge'):
#             polyline = []
#             for point in map_feature.road_edge.polyline:
#                 polyline.append([point.x, point.y, point.z])
#             polyline = torch.tensor(polyline, device=device)
#             road_edges.append(polyline)

    
#     return {'scenario_id': scenario.scenario_id,
#             'timestamps_seconds': list(scenario.timestamps_seconds),
#             'current_time_index': scenario.current_time_index,
#             'sdc_track_index': scenario.sdc_track_index,
#             'objects_of_interest': list(scenario.objects_of_interest),
#             'tracks': tracks,
#             'track_masks': track_masks,
#             'object_ids': object_ids.int(),
#             'object_types': object_types,
#             'road_edges': road_edges,
#             'predict_index': predict_index.int(),
#             'sim_agent_ids': torch.tensor(submission_specs.get_sim_agent_ids(scenario), device=device).int(),
#             'predict_agent_ids':  torch.sort(object_ids[predict_index])[0].int(),
#             }

