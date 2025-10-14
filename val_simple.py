import os
import pickle
import torch
from waymo_open_dataset.protos import sim_agents_metrics_pb2
from google.protobuf import text_format
import fast_sim_agents_metrics.metrics as sim_agents_metric_api
import fast_sim_agents_metrics.scenario_converter as scenario_converter
from tqdm import tqdm

def evaluate_single_file(scenario_path, predict_path, device='cuda:0'):
    # 加载场景数据
    with open(scenario_path, 'rb') as f:
        scenario = pickle.load(f)
    
    # 加载预测数据
    with open(predict_path, 'rb') as f:
        predict = pickle.load(f)
    
    # 将数据移动到指定设备
    predict['agent_id'] = torch.tensor(predict['agent_id'], device=device)
    predict['simulated_states'] = torch.tensor(predict['simulated_states'], device=device)
    
    # 提取真实场景
    gt_scenario = scenario_converter.extract_gt_scenario(scenario, device=device)
    
    # 计算指标
    scenario_metrics = sim_agents_metric_api.compute_scenario_metrics_for_bundle(gt_scenario, predict)
    
    return scenario_metrics
        

def main():
    # 设置路径
    scenario_dir = '/inspire/hdd/project/wuliqifa/chenxinyan-240108120066/lizeyu/catk/data/nusc_scenario_new/validation'
    predict_dir = '/inspire/hdd/project/wuliqifa/chenxinyan-240108120066/lizeyu/catk/result'
    
    # 获取文件列表
    files = [f for f in os.listdir(predict_dir) if f.endswith('.pkl')]
    print(f"Found {len(files)} files to process")
    
    # 检查是否有可用的GPU
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # 评估所有文件
    results = []
    for file in tqdm(files, desc="Processing files"):
        scenario_path = os.path.join(scenario_dir, file)
        predict_path = os.path.join(predict_dir, file)
        
        # 确保两个文件都存在
        if not os.path.exists(scenario_path):
            print(f"Warning: Scenario file {scenario_path} does not exist, skipping")
            continue
            
        if not os.path.exists(predict_path):
            print(f"Warning: Predict file {predict_path} does not exist, skipping")
            continue
            
        # 评估单个文件
        result = evaluate_single_file(scenario_path, predict_path, device)
        if result is not None:
            results.append(result)
    
    # 计算最终结果
    if not results:
        print("No results were generated. Check if files exist and are in correct format.")
        return
    
    final_result = {}
    metric_names = [
        'average_displacement_error',
        'min_average_displacement_error'
    ]
    
    for metric_name in metric_names:
        try:
            # 收集所有文件的结果
            metric_values = [result[metric_name] for result in results if metric_name in result]
            
            if metric_values:
                # 计算平均值
                if isinstance(metric_values[0], torch.Tensor):
                    # 如果是张量，先转换为numpy再计算
                    metric_values = [v.cpu().numpy() for v in metric_values]
                    final_result[metric_name] = sum(metric_values) / len(metric_values)
                else:
                    # 如果是标量，直接计算
                    final_result[metric_name] = sum(metric_values) / len(metric_values)
            else:
                final_result[metric_name] = 0
                print(f"Warning: No values found for metric {metric_name}")
                
        except Exception as e:
            print(f"Error calculating metric {metric_name}: {str(e)}")
            final_result[metric_name] = 0
    
    # 打印结果
    print("\nFinal Results:")
    for metric_name, value in final_result.items():
        print(f"{metric_name}: {value}")

if __name__ == '__main__':
    main()