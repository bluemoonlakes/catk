import pickle
import json
import torch
import numpy as np
from google.protobuf.json_format import MessageToDict

def pkl_to_text(input_file, output_file=None):
    """
    将 PKL 文件转换为可读文本格式
    
    参数:
        input_file: 输入的 PKL 文件路径
        output_file: 输出的文本文件路径（可选）
    """
    try:
        # 加载 PKL 文件
        with open(input_file, 'rb') as f:
            data = pickle.load(f)
        
        # 准备输出内容
        output_content = f"文件: {input_file}\n"
        output_content += "=" * 50 + "\n\n"
        
        # 处理不同类型的数据
        if hasattr(data, 'DESCRIPTOR'):  # 如果是 Protocol Buffers 消息
            output_content += "Protocol Buffers 消息:\n"
            output_content += str(MessageToDict(data))
        elif isinstance(data, (dict, list)):
            output_content += "字典/列表数据:\n"
            output_content += json.dumps(data, indent=2, default=handle_special_types)
        elif isinstance(data, (torch.Tensor, np.ndarray)):
            output_content += "张量/数组数据:\n"
            output_content += f"形状: {data.shape}\n"
            output_content += f"数据类型: {data.dtype}\n"
            output_content += "前10个值:\n"
            output_content += str(data.flatten()[:10] if data.size > 10 else data.flatten())
        else:
            output_content += "其他类型数据:\n"
            output_content += str(data)
        
        # 输出到文件或控制台
        if output_file:
            with open(output_file, 'w', encoding='utf-8') as f:
                f.write(output_content)
            print(f"已转换并保存到: {output_file}")
        else:
            print(output_content)
            
    except Exception as e:
        print(f"转换失败: {str(e)}")

def handle_special_types(obj):
    """处理无法直接 JSON 序列化的特殊类型"""
    if isinstance(obj, (torch.Tensor, np.ndarray)):
        return f"<{type(obj).__name__}: shape={obj.shape}, dtype={obj.dtype}>"
    elif hasattr(obj, 'DESCRIPTOR'):  # Protocol Buffers 消息
        return str(MessageToDict(obj))
    else:
        return str(obj)

# 使用示例
if __name__ == "__main__":
    # 转换单个文件
    pkl_to_text("/inspire/hdd/project/wuliqifa/chenxinyan-240108120066/lizeyu/catk/data/nusc_scenario_new/validation/0a0d6b8c2e884134a3b48df43d54c36a.pkl", "output.txt")
    
    # 或者批量转换目录中的所有 PKL 文件
    import glob
    for pkl_file in glob.glob("*.pkl"):
        txt_file = pkl_file.replace(".pkl", ".txt")
        pkl_to_text(pkl_file, txt_file)