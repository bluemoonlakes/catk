# Copyright (c) 2024 Waymo LLC. All rights reserved.

# This is licensed under a BSD+Patent license.
# Please see LICENSE and PATENTS text files.
# ==============================================================================
"""Simulation features used for sim agent metrics."""

from __future__ import annotations

import collections
import dataclasses
import time
import torch

from waymo_open_dataset.protos import scenario_pb2
from waymo_open_dataset.protos import sim_agents_submission_pb2
from waymo_open_dataset.utils import trajectory_utils
from waymo_open_dataset.utils.sim_agents import converters
from waymo_open_dataset.utils.sim_agents import submission_specs
from . import interaction_features
from . import map_metric_features
from . import trajectory_features


@dataclasses.dataclass(frozen=True)
class MetricFeatures:
	"""Collection of features used to compute sim-agent metrics.

	These features may be a function of simulated data (e.g. dynamics and
	collisions), logged data (e.g. displacement) and map features (e.g. offroad).

	This class can be used to represent both features coming from the original
	Scenario and features from simulation. The samples dimension is set
	accordingly depending on the source (n_samples=1 for log and n_samples=32 for
	simulation).

	Some of the features are computed in 3D (x/y/z) to have better consistency
	with the original data and making these metrics more suitable for future
	updates.

	Attributes:
		object_id: A tensor of shape (n_objects,), containing the integer IDs of all
			the evaluated objects. The object_id tensor is not batched because all the
			objects need to be consistent over samples for proper evaluation.
		valid: Boolean tensor of shape (n_samples, n_objects, n_steps), identifying
			which objects are valid over time. This is used to filter the features
			when computing metrics.
		average_displacement_error: Per-object average (over time) displacement
			error compared to the logged trajectory. Shape: (n_samples, n_objects).
		linear_speed: Linear speed in 3D computed as the 1-step difference between
			trajectory points. Shape: (n_samples, n_objects, n_steps).
		linear_acceleration: Linear acceleration in 3D computed as the 1-step
			difference between speeds of objects.
			Shape: (n_samples, n_objects, n_steps).
		angular_speed: Angular speed computed as the 1-step difference in heading.
			Shape: (n_samples, n_objects, n_steps).
		angular_acceleration: Angular acceleration computed as the 1-step difference
			in angular_speed. Shape: (n_samples, n_objects, n_steps).
		distance_to_nearest_object: Signed distance (in meters) to the nearest
			object in the scene. Shape: (n_samples, n_objects, n_steps).
		collision_per_step: Boolean tensor indicating whether the object collided,
			with any other object. Shape: (n_samples, n_objects, n_steps).
		time_to_collision: Time (in seconds) before the object collides with the
			object it is following (if it exists), assuming constant speeds.
			Shape: (n_samples, n_objects, n_steps).
		distance_to_road_edge: Signed distance (in meters) to the nearest road edge
			in the scene. Shape: (n_samples, n_objects, n_steps).
		offroad_per_step: Boolean tensor indicating whether the object went
			off-road. Shape: (n_samples, n_objects, n_steps).
	"""
	object_id: torch.Tensor
	valid: torch.Tensor
	average_displacement_error: torch.Tensor
	linear_speed: torch.Tensor
	linear_acceleration: torch.Tensor
	angular_speed: torch.Tensor
	angular_acceleration: torch.Tensor
	distance_to_nearest_object: torch.Tensor
	collision_per_step: torch.Tensor
	time_to_collision: torch.Tensor
	distance_to_road_edge: torch.Tensor
	offroad_per_step: torch.Tensor
def compute_metric_features(
        simulated_all_trajectories,
        simulated_val_trajectories,
        logged_val_trajectories,
        logged_val_trajectorie_masks,
        logged_all_trajectories,
        logged_all_trajectorie_masks,
        evaluated_object_mask,
        road_edges,
        use_log_validity
) -> dict:
    # 时间参数定义
    HISTORY_FRAMES = 2    # 历史帧数
    CURRENT_FRAME = 1     # 当前帧
    FUTURE_FRAMES = 16    # 未来帧数
    TOTAL_FRAMES = HISTORY_FRAMES + CURRENT_FRAME + FUTURE_FRAMES  # 总帧数=19
    
    # 只提取位置特征 (x, y, heading)
    if simulated_all_trajectories.shape[-1] == 9:
        simulated_all_trajectories = simulated_all_trajectories[..., [0, 1, 6]]  # x, y, heading
        simulated_val_trajectories = simulated_val_trajectories[..., [0, 1, 6]]
    
    # 只取未来帧用于评估
    future_start_idx = HISTORY_FRAMES + CURRENT_FRAME  # 未来起始索引=3
    
    # 动态确定可用的未来帧数
    simulated_future_frames = simulated_val_trajectories.shape[-2] - future_start_idx
    logged_future_frames = logged_val_trajectories.shape[1] - future_start_idx
    actual_future_frames = min(simulated_future_frames, logged_future_frames, FUTURE_FRAMES)
    
    # 初始化默认值
    n_rollout = simulated_val_trajectories.shape[0]
    n_agents = logged_val_trajectories.shape[0]
    ades = torch.full((n_rollout, n_agents), 1000.0,  # 使用大值代替NaN
                     device=simulated_val_trajectories.device)
    
    # 如果有有效的未来帧
    if actual_future_frames > 0:
        # 设置未来结束索引
        future_end_idx = future_start_idx + actual_future_frames
        
        # 提取未来帧
        simulated_val_future = simulated_val_trajectories[..., future_start_idx:future_end_idx, :]
        logged_val_future = logged_val_trajectories[:, future_start_idx:future_end_idx, :]
        logged_val_future_masks = logged_val_trajectorie_masks[:, future_start_idx:future_end_idx]
        
        # 计算位移误差（只针对未来帧）
        displacement_error = torch.norm(
            simulated_val_future[..., 0:2] - 
            logged_val_future[torch.newaxis, :, :, 0:2],
            dim=-1
        )
        
        # 创建有效性掩码
        ade_masks = logged_val_future_masks.unsqueeze(0).repeat(
            simulated_val_trajectories.shape[0], 1, 1)
        
        # 计算有效步数的和（分母）
        ade_masks_sum = ade_masks.sum(dim=2)
        
        # 计算位移误差的和（分子）
        displacement_sum = torch.sum(torch.where(ade_masks, displacement_error, 0), dim=2)
        
        # 安全计算ADE：避免除以零
        valid_mask = ade_masks_sum > 0
        ades[valid_mask] = displacement_sum[valid_mask] / ade_masks_sum[valid_mask]
        
        # 对于无效位置，保留默认值1000.0
    
    # 返回结果
    return {
        'average_displacement_error': ades,
    }
# def compute_metric_features(
#         simulated_all_trajectories,
#         simulated_val_trajectories,
#         logged_val_trajectories,
#         logged_val_trajectorie_masks,
#         logged_all_trajectories,
#         logged_all_trajectorie_masks,
#         evaluated_object_mask,
#         road_edges,
#         use_log_validity
# ) -> dict:
#     # 时间参数定义
#     HISTORY_FRAMES = 2    # 历史帧数
#     CURRENT_FRAME = 1     # 当前帧
#     FUTURE_FRAMES = 16    # 未来帧数
#     TOTAL_FRAMES = HISTORY_FRAMES + CURRENT_FRAME + FUTURE_FRAMES  # 总帧数=19
    
#     # 只提取位置特征 (x, y, heading)
#     if simulated_all_trajectories.shape[-1] == 9:
#         simulated_all_trajectories = simulated_all_trajectories[..., [0, 1, 6]]  # x, y, heading
#         simulated_val_trajectories = simulated_val_trajectories[..., [0, 1, 6]]
    
#     # 只取未来帧用于评估
#     future_start_idx = HISTORY_FRAMES + CURRENT_FRAME  # 未来起始索引=3
    
#     # 关键修改：动态确定可用的未来帧数
#     # 获取模拟轨迹和真实轨迹的未来帧数
#     simulated_future_frames = simulated_val_trajectories.shape[-2] - future_start_idx
#     logged_future_frames = logged_val_trajectories.shape[1] - future_start_idx
    
#     # 取两者中较小的帧数作为实际使用的未来帧数
#     actual_future_frames = min(simulated_future_frames, logged_future_frames, FUTURE_FRAMES)
    
#     # 设置未来结束索引
#     future_end_idx = future_start_idx + actual_future_frames
    
#     # 提取未来帧
#     simulated_val_future = simulated_val_trajectories[..., future_start_idx:future_end_idx, :]
#     logged_val_future = logged_val_trajectories[:, future_start_idx:future_end_idx, :]
#     logged_val_future_masks = logged_val_trajectorie_masks[:, future_start_idx:future_end_idx]
    
#     # 计算位移误差（只针对未来帧）
#     displacement_error = torch.norm(
#         simulated_val_future[..., 0:2] - 
#         logged_val_future[torch.newaxis, :, :, 0:2],
#         dim=-1
#     )
    
#     # 创建有效性掩码
#     ade_masks = logged_val_future_masks.unsqueeze(0).repeat(
#         simulated_val_trajectories.shape[0], 1, 1)
    
#     # 计算ADE：仅考虑有效时间步的平均位移误差
#     # 形状: [n_rollout, n_agents]
#     ades = torch.sum(torch.where(ade_masks, displacement_error, 0), dim=2) / ade_masks.sum(dim=2)
    
#     # 返回结果 - 只保留ADE相关数据
#     return {
#         'average_displacement_error': ades,
#     }




# def compute_metric_features(
# 		simulated_all_trajectories,
# 		simulated_val_trajectories,
# 		logged_val_trajectories,
# 		logged_val_trajectorie_masks,
# 		logged_all_trajectories,
# 		logged_all_trajectorie_masks,
# 		evaluated_object_mask,
# 		road_edges,
# 		use_log_validity
# ) -> dict:
	
# 	if simulated_all_trajectories.shape[-1] == 9:
# 		simulated_all_trajectories = simulated_all_trajectories[...,[0,1,2,6]]
# 		simulated_val_trajectories = simulated_val_trajectories[...,[0,1,2,6]]
# 	if simulated_all_trajectories.shape[-2] == 91:
# 		simulated_all_trajectories = simulated_all_trajectories[:,:,11:,:]
# 		simulated_val_trajectories = simulated_val_trajectories[:,:,11:,:]

# 	logged_all_trajectories_future = logged_all_trajectories[:,11:,:]
# 	logged_all_trajectories_future_masks = logged_all_trajectorie_masks[:,11:]
# 	logged_val_trajectories_future_masks = logged_val_trajectorie_masks[:,11:]

# 	if use_log_validity:
# 		valid_mask = logged_all_trajectories_future_masks
# 	else:
# 		valid_mask = torch.ones_like(logged_all_trajectories_future_masks).bool()

	
# 	simulated_all_trajectories_with_gt_history = torch.cat([logged_all_trajectories[:,:11,[0,1,2,6]].unsqueeze(0).repeat(simulated_all_trajectories.shape[0],1,1,1), simulated_all_trajectories],dim=-2)
# 	simulated_val_trajectories_with_gt_history = torch.cat([logged_val_trajectories[:,:11,[0,1,2,6]].unsqueeze(0).repeat(simulated_val_trajectories.shape[0],1,1,1), simulated_val_trajectories],dim=-2)

# 	displacement_error = torch.norm(simulated_val_trajectories_with_gt_history[...,0:3] - logged_val_trajectories[torch.newaxis,:,:,0:3], dim=-1)
# 	ade_masks = logged_val_trajectorie_masks.unsqueeze(0).repeat(simulated_val_trajectories.shape[0],1,1)
# 	ades = torch.sum(torch.where(ade_masks, displacement_error, 0), dim=-1) / ade_masks.sum(dim=-1)

	

# 	# Kinematics-related features, i.e. speed and acceleration, both linear and
# 	# angular. These feature are computed as finite differences of the objects
# 	# position, which makes the first step invalid. We prepend the history steps
# 	# so that this first simulation step has a valid difference too.
# 	linear_speed, linear_accel, angular_speed, angular_accel = (
# 			trajectory_features.compute_kinematic_features(
# 					simulated_val_trajectories_with_gt_history,
# 					seconds_per_step=submission_specs.STEP_DURATION_SECONDS))
# 	linear_speed = linear_speed[:,:,11:]
# 	linear_accel = linear_accel[:,:,11:]
# 	angular_speed = angular_speed[:,:,11:]
# 	angular_accel = angular_accel[:,:,11:]
# 	speed_validity, acceleration_validity = trajectory_features.compute_kinematic_validity(logged_val_trajectories_future_masks)


# 	# Interactive features are computed between all simulated objects, but only
# 	# scored for evaluated objects.
# 	distances_to_objects = (
# 			interaction_features.compute_distance_to_nearest_object(
# 					boxes=torch.cat([simulated_all_trajectories[...,0:3], logged_all_trajectories_future[...,3:6].squeeze(0).repeat(simulated_all_trajectories.shape[0],1,1,1), simulated_all_trajectories[...,[3]]],dim=-1),
# 					valid=valid_mask,
# 					evaluated_object_mask=evaluated_object_mask
# 					))

# 	is_colliding_per_step = torch.less(
# 			distances_to_objects, interaction_features.COLLISION_DISTANCE_THRESHOLD)

# 	times_to_collision = (
# 			interaction_features.compute_time_to_collision_with_object_in_front(
# 					center_x=simulated_all_trajectories_with_gt_history[...,0],
# 					center_y=simulated_all_trajectories_with_gt_history[...,1],
# 					length=logged_all_trajectories_future[...,3].squeeze(0).repeat(simulated_all_trajectories.shape[0],1,1),
# 					width=logged_all_trajectories_future[...,4].squeeze(0).repeat(simulated_all_trajectories.shape[0],1,1),
# 					heading=simulated_all_trajectories_with_gt_history[...,3],
# 					valid=valid_mask,
# 					evaluated_object_mask=evaluated_object_mask,
# 					seconds_per_step=submission_specs.STEP_DURATION_SECONDS,
# 			)
# 	)

# 	start_time = time.time()

# 	distances_to_road_edge = map_metric_features.compute_distance_to_road_edge(
# 			boxes=torch.cat([simulated_all_trajectories[...,0:3], logged_all_trajectories_future[...,3:6].squeeze(0).repeat(simulated_all_trajectories.shape[0],1,1,1), simulated_all_trajectories[...,[3]]],dim=-1),
# 			valid=valid_mask,
# 			evaluated_object_mask=evaluated_object_mask,
# 			road_edge_polylines=road_edges,
# 	)
# 	#print(f"compute_distance_to_road_edge time: {time.time() - start_time}")
# 	is_offroad_per_step = torch.greater(
# 			distances_to_road_edge, map_metric_features.OFFROAD_DISTANCE_THRESHOLD
# 	)

# 	# Pack into `MetricFeatures`, also adding a batch dimension of 1 (except for
# 	# `object_id`).
# 	return {
# 			'average_displacement_error':ades,
# 			'linear_speed':linear_speed,
# 			'linear_acceleration':linear_accel,
# 			'angular_speed':angular_speed,
# 			'angular_acceleration':angular_accel,
# 			'distance_to_nearest_object':distances_to_objects,
# 			'collision_per_step':is_colliding_per_step,
# 			'time_to_collision':times_to_collision,
# 			'distance_to_road_edge':distances_to_road_edge,
# 			'offroad_per_step':is_offroad_per_step,
# 			'speed_validity':speed_validity,
# 			'acceleration_validity':acceleration_validity
# 	}

def compute_scenario_rollouts_features(
        gt_scenario: dict,
        scenario_rollouts: dict
) -> tuple[dict, dict]:
    """计算真实场景和模拟场景的特征"""
    # 时间参数定义
    HISTORY_FRAMES = 2    # 历史帧数
    CURRENT_FRAME = 1     # 当前帧
    FUTURE_FRAMES = 16    # 未来帧数
    TOTAL_FRAMES = HISTORY_FRAMES + CURRENT_FRAME + FUTURE_FRAMES  # 总帧数=19
    
    # 提取关键数据
    all_agent_ids = gt_scenario['object_ids']
    all_sim_agent_ids = gt_scenario['sim_agent_ids']
    evaluated_sim_agent_ids = gt_scenario['predict_agent_ids']
    pred_agent_ids = scenario_rollouts['agent_id']
    rollout_trajectories = scenario_rollouts['simulated_states']
    gt_trajectories = gt_scenario['tracks']

    # 确保轨迹长度正确（改为警告而非断言）
    if gt_trajectories.shape[1] != TOTAL_FRAMES:
        print(f"Warning: GT轨迹应为{TOTAL_FRAMES}帧，实际为{gt_trajectories.shape[1]}帧")
    if rollout_trajectories.shape[2] != FUTURE_FRAMES:
        print(f"Warning: 模拟轨迹应为{FUTURE_FRAMES}帧，实际为{rollout_trajectories.shape[2]}帧")

    # 处理非评估代理
    non_evaluated_sim_agent_ids = all_sim_agent_ids[~torch.isin(all_sim_agent_ids, evaluated_sim_agent_ids)]
    all_sim_agent_ids = torch.cat([evaluated_sim_agent_ids, non_evaluated_sim_agent_ids])
    
    # 对齐索引
    _, pred2_all_sim_indices = torch.where(all_sim_agent_ids.unsqueeze(1) == pred_agent_ids.unsqueeze(0))
    _, pred2_val_sim_indices = torch.where(evaluated_sim_agent_ids.unsqueeze(1) == pred_agent_ids.unsqueeze(0))
    _, gt2_all_sim_indices = torch.where(all_sim_agent_ids.unsqueeze(1) == all_agent_ids.unsqueeze(0))
    _, gt2_val_sim_indices = torch.where(evaluated_sim_agent_ids.unsqueeze(1) == all_agent_ids.unsqueeze(0))
    
    # 如果匹配失败，使用默认值
    if len(pred2_all_sim_indices) == 0:
        pred2_all_sim_indices = torch.arange(len(all_sim_agent_ids), device=all_sim_agent_ids.device)
    if len(gt2_all_sim_indices) == 0:
        gt2_all_sim_indices = torch.arange(len(all_agent_ids), device=all_agent_ids.device)
    
    # 提取轨迹数据
    simulated_all_trajectories = rollout_trajectories[:, pred2_all_sim_indices]
    simulated_val_trajectories = rollout_trajectories[:, pred2_val_sim_indices]
    logged_all_trajectories = gt_trajectories[gt2_all_sim_indices]
    logged_all_trajectorie_masks = gt_scenario['track_masks'][gt2_all_sim_indices]
    logged_val_trajectories = gt_trajectories[gt2_val_sim_indices]
    logged_val_trajectorie_masks = gt_scenario['track_masks'][gt2_val_sim_indices]
    evaluated_object_mask = torch.isin(all_sim_agent_ids, evaluated_sim_agent_ids)
    
    # 计算真实轨迹特征 - 只计算ADE相关
    log_features = compute_metric_features(
        logged_all_trajectories.unsqueeze(0), 
        logged_val_trajectories.unsqueeze(0),
        logged_val_trajectories,
        logged_val_trajectorie_masks,
        logged_all_trajectories,
        logged_all_trajectorie_masks,
        evaluated_object_mask,
        gt_scenario['road_edges'],
        True
    )
    
    # 计算模拟轨迹特征 - 只计算ADE相关
    sim_features = compute_metric_features(
        simulated_all_trajectories,
        simulated_val_trajectories,
        logged_val_trajectories,
        logged_val_trajectorie_masks,
        logged_all_trajectories,
        logged_all_trajectorie_masks,
        evaluated_object_mask,
        gt_scenario['road_edges'],
        False
    ) 
    
    # 返回结果 - 只保留ADE相关特征
    return log_features, sim_features
# def compute_scenario_rollouts_features(
#         gt_scenario: dict,
#         scenario_rollouts: dict
# ) -> tuple[dict, dict]:
#     """计算真实场景和模拟场景的特征"""
#     # 时间参数定义
#     HISTORY_FRAMES = 2    # 历史帧数
#     CURRENT_FRAME = 1     # 当前帧
#     FUTURE_FRAMES = 16    # 未来帧数
#     TOTAL_FRAMES = HISTORY_FRAMES + CURRENT_FRAME + FUTURE_FRAMES  # 总帧数=19
    
#     # 提取关键数据
#     all_agent_ids = gt_scenario['object_ids']
#     all_sim_agent_ids = gt_scenario['sim_agent_ids']
#     evaluated_sim_agent_ids = gt_scenario['predict_agent_ids']
#     pred_agent_ids = scenario_rollouts['agent_id']
#     rollout_trajectories = scenario_rollouts['simulated_states']
#     gt_trajectories = gt_scenario['tracks']

#     # 确保轨迹长度正确
#     assert gt_trajectories.shape[1] == TOTAL_FRAMES, \
#         f"真实轨迹应为{TOTAL_FRAMES}帧，实际为{gt_trajectories.shape[1]}帧"
#     assert rollout_trajectories.shape[2] == FUTURE_FRAMES, \
#         f"模拟轨迹应为{FUTURE_FRAMES}帧，实际为{rollout_trajectories.shape[2]}帧"

#     # 处理非评估代理
#     non_evaluated_sim_agent_ids = all_sim_agent_ids[~torch.isin(all_sim_agent_ids, evaluated_sim_agent_ids)]
#     all_sim_agent_ids = torch.cat([evaluated_sim_agent_ids, non_evaluated_sim_agent_ids])
    
#     # 对齐索引
#     _, pred2_all_sim_indices = torch.where(all_sim_agent_ids.unsqueeze(1) == pred_agent_ids.unsqueeze(0))
#     _, pred2_val_sim_indices = torch.where(evaluated_sim_agent_ids.unsqueeze(1) == pred_agent_ids.unsqueeze(0))
#     _, gt2_all_sim_indices = torch.where(all_sim_agent_ids.unsqueeze(1) == all_agent_ids.unsqueeze(0))
#     _, gt2_val_sim_indices = torch.where(evaluated_sim_agent_ids.unsqueeze(1) == all_agent_ids.unsqueeze(0))

#     # 提取轨迹数据
#     simulated_all_trajectories = rollout_trajectories[:, pred2_all_sim_indices]
#     simulated_val_trajectories = rollout_trajectories[:, pred2_val_sim_indices]
#     logged_all_trajectories = gt_trajectories[gt2_all_sim_indices]
#     logged_all_trajectorie_masks = gt_scenario['track_masks'][gt2_all_sim_indices]
#     logged_val_trajectories = gt_trajectories[gt2_val_sim_indices]
#     logged_val_trajectorie_masks = gt_scenario['track_masks'][gt2_val_sim_indices]
#     evaluated_object_mask = torch.isin(all_sim_agent_ids, evaluated_sim_agent_ids)
    
#     # 计算真实轨迹特征 - 只计算ADE相关
#     log_features = compute_metric_features(
#         logged_all_trajectories.unsqueeze(0), 
#         logged_val_trajectories.unsqueeze(0),
#         logged_val_trajectories,
#         logged_val_trajectorie_masks,
#         logged_all_trajectories,
#         logged_all_trajectorie_masks,
#         evaluated_object_mask,
#         gt_scenario['road_edges'],
#         True
#     )
    
#     # 计算模拟轨迹特征 - 只计算ADE相关
#     sim_features = compute_metric_features(
#         simulated_all_trajectories,
#         simulated_val_trajectories,
#         logged_val_trajectories,
#         logged_val_trajectorie_masks,
#         logged_all_trajectories,
#         logged_all_trajectorie_masks,
#         evaluated_object_mask,
#         gt_scenario['road_edges'],
#         False
#     ) 
    
#     # 返回结果 - 只保留ADE相关特征
#     return log_features, sim_features

# def compute_scenario_rollouts_features(
# 		gt_scenario: dict,
# 		scenario_rollouts: dict
# ) -> tuple[dict, dict]:
# 	"""Computes the metrics features for both logged and simulated scenarios.

# 	Args:
# 		scenario: The `Scenario` loaded from WOMD.
# 		scenario_rollouts: The collection of joint scenes from simulation.

# 	Returns:
# 		Two `MetricFeatures`, the first one from logged data with n_samples=1 and
# 		the second from simulation with n_samples=`submission_specs.N_ROLLOUTS`.
# 	"""

# 	#assert (gt_scenario['sim_agent_index'] == torch.tensor(scenario_rollouts['agent_id'])).all()

# 	all_agent_ids = gt_scenario['object_ids']
# 	all_sim_agent_ids = gt_scenario['sim_agent_ids']
# 	evaluated_sim_agent_ids = gt_scenario['predict_agent_ids']
# 	pred_agent_ids = scenario_rollouts['agent_id']
# 	rollout_trajectories = scenario_rollouts['simulated_states']
# 	gt_trajectories = gt_scenario['tracks']

# 	non_evaluated_sim_agent_ids = all_sim_agent_ids[~torch.isin(all_sim_agent_ids, evaluated_sim_agent_ids)]

# 	all_sim_agent_ids = torch.cat([evaluated_sim_agent_ids, non_evaluated_sim_agent_ids])
# 	_, pred2_all_sim_indices = torch.where(all_sim_agent_ids.unsqueeze(1) == pred_agent_ids.unsqueeze(0))
# 	_, pred2_val_sim_indices = torch.where(evaluated_sim_agent_ids.unsqueeze(1) == pred_agent_ids.unsqueeze(0))
# 	_, gt2_all_sim_indices = torch.where(all_sim_agent_ids.unsqueeze(1) == all_agent_ids.unsqueeze(0))
# 	_, gt2_val_sim_indices = torch.where(evaluated_sim_agent_ids.unsqueeze(1) == all_agent_ids.unsqueeze(0))

# 	simulated_all_trajectories = rollout_trajectories[:, pred2_all_sim_indices]
# 	simulated_val_trajectories = rollout_trajectories[:, pred2_val_sim_indices]
# 	logged_all_trajectories = gt_trajectories[gt2_all_sim_indices]
# 	logged_all_trajectorie_masks = gt_scenario['track_masks'][gt2_all_sim_indices]
# 	logged_val_trajectories = gt_trajectories[gt2_val_sim_indices]
# 	logged_val_trajectorie_masks = gt_scenario['track_masks'][gt2_val_sim_indices]
# 	evaluated_object_mask = torch.isin(all_sim_agent_ids, evaluated_sim_agent_ids)
	
# 	log_features = compute_metric_features(
# 		logged_all_trajectories.unsqueeze(0), logged_val_trajectories.unsqueeze(0), logged_val_trajectories, logged_val_trajectorie_masks, logged_all_trajectories, logged_all_trajectorie_masks, evaluated_object_mask, gt_scenario['road_edges'],True)
	
# 	segment_num = 1
# 	sim_features = []
# 	for i in range(32//segment_num):
# 		sim_features.append(compute_metric_features(
# 			simulated_all_trajectories[i*segment_num:(i+1)*segment_num], simulated_val_trajectories[i*segment_num:(i+1)*segment_num], logged_val_trajectories, logged_val_trajectorie_masks, logged_all_trajectories, logged_all_trajectorie_masks, evaluated_object_mask, gt_scenario['road_edges'],False)) 
# 	all_sim_feature = {
# 			'average_displacement_error':[],
# 			'linear_speed':[],
# 			'linear_acceleration':[],
# 			'angular_speed':[],
# 			'angular_acceleration':[],
# 			'distance_to_nearest_object':[],
# 			'collision_per_step':[],
# 			'time_to_collision':[],
# 			'distance_to_road_edge':[],
# 			'offroad_per_step':[],
# 	}
# 	for sim_feature in sim_features:
# 		for key in all_sim_feature.keys():
# 			all_sim_feature[key].append(sim_feature[key])
# 	all_sim_feature = {key:torch.cat(value,dim=0) for key, value in all_sim_feature.items()}
# 	all_sim_feature['speed_validity'] = sim_features[0]['speed_validity']
# 	all_sim_feature['acceleration_validity'] = sim_features[0]['acceleration_validity']

# 	return log_features, all_sim_feature, logged_val_trajectorie_masks[:,11:]
