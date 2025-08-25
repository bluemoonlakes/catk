import numpy as np
import os
import pickle
import torch
import torch.multiprocessing as mp
from torch.multiprocessing import Process, Queue, Manager
from queue import Empty
from waymo_open_dataset.protos import sim_agents_submission_pb2
from google.protobuf import text_format
from waymo_open_dataset.protos import sim_agents_metrics_pb2
import fast_sim_agents_metrics.metrics as sim_agents_metric_api
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
import fast_sim_agents_metrics.scenario_converter as scenario_converter
def worker(rank, scenario_dir, predict_dir, file_queue, sim_agent_eval_config, result_queue):
    # 设置当前进程使用的GPU
    torch.cuda.set_device(rank)
    
    while True:
        try:
            # 从队列中获取下一个文件，如果队列为空则退出
            file = file_queue.get_nowait()
            try:
                with open(os.path.join(scenario_dir, file), 'rb') as f:
                    scenario = pickle.load(f)
                with open(os.path.join(predict_dir, file), 'rb') as f:
                    predict = pickle.load(f)    
                predict['agent_id'] = torch.tensor(predict['agent_id'],device=rank)
                predict['simulated_states'] = torch.tensor(predict['simulated_states'],device=rank) #提取predict中的信息
                gt_scenario = scenario_converter.extract_gt_scenario(scenario, device=rank)         #对于gt数据提取关键信息,返回一个处理好的字典
                scenario_metrics = sim_agents_metric_api.compute_scenario_metrics_for_bundle(sim_agent_eval_config, gt_scenario, predict)
                result_queue.put(scenario_metrics)
            except Exception as e:
                print(f"Error processing file {file} on GPU {rank}: {str(e)}")
        except Empty:
            break
import traceback  # 添加这个导入

def main():
    scenario_dir = '/data1/lqf/MMSim++/catk/data/waymo_style_nuscenes_19steps_2hz/validation'
    predict_dir = '/data1/lqf/MMSim++/catk/result'
    files = os.listdir(predict_dir)
    
    # 只收集 ADE 和 minADE 结果
    ade_results = []
    min_ade_results = []
    
    # 处理所有文件
    for file in tqdm(files, desc="Processing files"):
        try:
            # 加载场景和预测数据
            with open(os.path.join(scenario_dir, file), 'rb') as f:
                scenario = pickle.load(f)
            with open(os.path.join(predict_dir, file), 'rb') as f:
                predict = pickle.load(f)
            
            # 将预测数据移动到GPU - 修复警告
            predict['agent_id'] = torch.as_tensor(predict['agent_id'], device='cuda:0')
            predict['simulated_states'] = torch.as_tensor(predict['simulated_states'], device='cuda:0')
            
            # 提取真实场景数据
            gt_scenario = scenario_converter.extract_gt_scenario(scenario, device='cuda:0')
            
            # 计算指标 - 只关注ADE和minADE
            scenario_metrics = sim_agents_metric_api.compute_scenario_metrics_for_bundle(
                gt_scenario, predict
            )
            
            # 收集结果
            ade_value = scenario_metrics['average_displacement_error']
            min_ade_value = scenario_metrics['min_average_displacement_error']
            
            # 添加调试信息
            if ade_value > 100.0:  # 异常大值
                print(f"High ADE in {file}: {ade_value:.2f}")
            
            ade_results.append(ade_value)
            min_ade_results.append(min_ade_value)
            
        except Exception as e:
            # 详细打印错误信息和堆栈跟踪
            print(f"\n\n{'='*50}\nError processing file {file}:")
            print(f"Error type: {type(e).__name__}")
            print(f"Error message: {str(e)}")
            print("\nStack trace:")
            traceback.print_exc()  # 打印完整的堆栈跟踪
            print(f"{'='*50}\n")
            
            # 添加大值代替NaN
            ade_results.append(1000.0)
            min_ade_results.append(1000.0)
    
    # 计算平均指标，忽略极端大值
    ade_results = np.array(ade_results)
    min_ade_results = np.array(min_ade_results)
    
    # 过滤掉异常大值（大于500）
    valid_ade = ade_results[ade_results < 500.0]
    valid_min_ade = min_ade_results[min_ade_results < 500.0]
    
    # 计算平均指标
    avg_ade = np.mean(valid_ade) if len(valid_ade) > 0 else float('nan')
    avg_min_ade = np.mean(valid_min_ade) if len(valid_min_ade) > 0 else float('nan')
    
    # 打印结果
    print("\nFinal Results:")
    print(f"Files processed: {len(files)}")
    print(f"Valid ADE samples: {len(valid_ade)}")
    print(f"Average Displacement Error (ADE): {avg_ade:.4f}")
    print(f"Minimum Average Displacement Error (minADE): {avg_min_ade:.4f}")
    
    # 打印异常情况统计
    print(f"\nWarnings:")
    print(f"Files with high ADE (>100): {(ade_results > 100).sum()}")
    print(f"Files with invalid data: {(ade_results == 1000.0).sum()}")

if __name__ == '__main__':
    main()












# def main():
#     scenario_dir = '/data1/lqf/MMSim++/catk/data/waymo_style_nuscenes_19steps_2hz/validation'
#     predict_dir = '/data1/lqf/MMSim++/catk/results'
#     files = os.listdir(predict_dir)
    
#     #assert len(os.listdir(scenario_dir)) == len(os.listdir(predict_dir))
#     with open('/data1/lqf/conda_envs/smart/lib/python3.9/site-packages/waymo_open_dataset/wdl_limited/sim_agents_metrics/challenge_2024_config.textproto','r') as f:
#         sim_agent_eval_config = sim_agents_metrics_pb2.SimAgentMetricsConfig()
#         text_format.Parse(f.read(), sim_agent_eval_config)
    
#     # 获取可用的GPU数量
#     num_gpus = torch.cuda.device_count()
#     print(f"Using {num_gpus} GPUs")
    
#     # 创建进程管理器
#     manager = Manager()
    
#     # 创建文件队列和结果队列
#     file_queue = manager.Queue()
#     result_queue = manager.Queue()
    
#     # 将所有文件放入队列
#     for file in files:
#         file_queue.put(file)
    
#     # 启动多个进程
#     processes = []
#     for i in range(num_gpus):
#         p = Process(target=worker, args=(i, scenario_dir, predict_dir, file_queue, sim_agent_eval_config, result_queue))
#         p.start()
#         processes.append(p)
    
#     # 收集结果
#     results = []
#     with tqdm(total=len(files), desc="Processing files") as pbar:
#         while len(results) < len(files):
#             result = result_queue.get()
#             results.append(result)
#             pbar.update(1)
    
#     # 等待所有进程完成
#     for p in processes:
#         p.join()
    
#     # 计算最终结果
#     final_result = {}
#     for metric_name in ['metametric',
#                         'linear_speed_likelihood','linear_acceleration_likelihood','angular_speed_likelihood',
#                         'angular_acceleration_likelihood','distance_to_nearest_object_likelihood','distance_to_road_edge_likelihood',
#                         'collision_indication_likelihood','time_to_collision_likelihood','simulated_collision_rate',
#                         'simulated_offroad_rate','average_displacement_error','min_average_displacement_error']:
#         final_result[metric_name] = 0
#         for result in results:
#             final_result[metric_name] += result[metric_name]
#         final_result[metric_name] /= len(results)

#     print(final_result)

# if __name__ == '__main__':
#     mp.set_start_method('spawn')
#     main()