import os
import pickle
import shutil
import torch
def process_pkl_files(source_dir, target_dir, processing_function):
    """
    遍历源目录下的所有pkl文件，处理并保存到目标目录
    
    Args:
        source_dir (str): 源目录路径
        target_dir (str): 目标目录路径
        processing_function (function): 处理pkl文件的函数，接受一个参数（加载的数据）并返回处理后的数据
    """
    # 确保目标目录存在
    os.makedirs(target_dir, exist_ok=True)
    
    # 遍历源目录下的所有文件
    for filename in os.listdir(source_dir):
        if filename.endswith('.pkl'):
            source_path = os.path.join(source_dir, filename)
            target_path = os.path.join(target_dir, filename)
            
            print(f"处理文件: {filename}")
            
            try:
                # 读取pkl文件
                with open(source_path, 'rb') as f:
                    data = pickle.load(f)
                
                # 使用处理函数处理数据
                processed_data = processing_function(data)
                
                # 保存处理后的数据到目标目录
                with open(target_path, 'wb') as f:
                    pickle.dump(processed_data, f)
                
                print(f"成功处理并保存: {filename}")
                
            except Exception as e:
                print(f"处理文件 {filename} 时出错: {e}")

# 示例处理函数 - 你需要根据你的需求修改这个函数
def my_processing_function(data):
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

# 使用示例
if __name__ == "__main__":
    source_directory = "/inspire/hdd/project/wuliqifa/chenxinyan-240108120066/lizeyu/catk/data/nuscenes/val"  # 替换为你的源目录路径
    target_directory = "/inspire/hdd/project/wuliqifa/chenxinyan-240108120066/lizeyu/catk/data/nuscenes/val_process"  # 替换为你的目标目录路径
    
    # 调用函数处理pkl文件
    process_pkl_files(source_directory, target_directory, my_processing_function)