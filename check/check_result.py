import pickle
import json
import torch
import numpy as np

def pkl_to_text_detailed(input_file, output_file=None, max_elements=1000):
    """
    将 PKL 文件转换为详细文本格式，显示更多数据内容
    """
    try:
        # 加载 PKL 文件
        with open(input_file, 'rb') as f:
            data = pickle.load(f)
        
        # 准备输出内容
        output_content = f"文件: {input_file}\n"
        output_content += "=" * 50 + "\n\n"
        
        # 处理字典数据
        if isinstance(data, dict):
            output_content += "字典数据:\n"
            for key, value in data.items():
                output_content += f"\n键: {key}\n"
                output_content += f"值类型: {type(value)}\n"
                
                if isinstance(value, (torch.Tensor, np.ndarray)):
                    output_content += f"形状: {value.shape}\n"
                    output_content += f"数据类型: {value.dtype}\n"
                    
                    # 展平并获取前 max_elements 个元素
                    flat_data = value.flatten()
                    output_content += f"前 {min(max_elements, len(flat_data))} 个值:\n"
                    
                    # 格式化输出，每行10个值
                    for i in range(0, min(max_elements, len(flat_data)), 10):
                        end_idx = min(i + 10, min(max_elements, len(flat_data)))
                        values_line = " ".join([f"{x:.6f}" for x in flat_data[i:end_idx]])
                        output_content += values_line + "\n"
                        
                    if len(flat_data) > max_elements:
                        output_content += f"... (还有 {len(flat_data) - max_elements} 个值未显示)\n"
                        
                else:
                    output_content += f"值: {value}\n"
        
        # 输出到文件或控制台
        if output_file:
            with open(output_file, 'w', encoding='utf-8') as f:
                f.write(output_content)
            print(f"已转换并保存到: {output_file}")
        else:
            print(output_content)
            
    except Exception as e:
        print(f"转换失败: {str(e)}")

# 使用示例
pkl_to_text_detailed(
    "/inspire/hdd/project/wuliqifa/chenxinyan-240108120066/lizeyu/catk/result_debug/0323d6b741144f2a945da4027415efa1.pkl",
    "pred_val_output.txt",
    max_elements=100000  # 最多显示1000个元素
)