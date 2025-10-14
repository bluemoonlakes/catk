# Not a contribution
# Changes made by NVIDIA CORPORATION & AFFILIATES enabling <CAT-K> or otherwise documented as
# NVIDIA-proprietary are not a contribution and subject to the following terms and conditions:
# SPDX-FileCopyrightText: Copyright (c) <year> NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.

import pickle
from pathlib import Path
from typing import Callable, List, Optional
import os
import torch
import time
import json
from torch_geometric.data import Dataset

from src.utils import RankedLogger

log = RankedLogger(__name__, rank_zero_only=True)


class MultiDataset(Dataset):
    def __init__(
        self,
        raw_dir: str,
        transform: Callable,
        tfrecord_dir: Optional[str] = None,
    ) -> None:
        raw_dir = Path(raw_dir)
        self._raw_paths = [p.as_posix() for p in sorted(raw_dir.glob("*"))]
        self._num_samples = len(self._raw_paths)

        self._tfrecord_dir = Path(tfrecord_dir) if tfrecord_dir is not None else None

        log.info("Length of {} dataset is ".format(raw_dir) + str(self._num_samples))
        super(MultiDataset, self).__init__(
            transform=transform, pre_transform=None, pre_filter=None
        )

    @property
    def raw_paths(self) -> List[str]:
        return self._raw_paths

    def len(self) -> int:
        return self._num_samples

    def get(self, idx: int):
        with open(self.raw_paths[idx], "rb") as handle:
            data = pickle.load(handle)

        if self._tfrecord_dir is not None:
            data["tfrecord_path"] = (
                self._tfrecord_dir / (data["scenario_id"] + ".tfrecords")
            ).as_posix()
        return data
    # def calculate_data_size(self, data):
    #     """计算数据中所有张量的元素总数"""
    #     total_size = 0
    #     if isinstance(data, dict):
    #         for key, value in data.items():
    #             total_size += self.calculate_data_size(value)
    #     elif isinstance(data, (list, tuple)):
    #         for item in data:
    #             total_size += self.calculate_data_size(item)
    #     elif hasattr(data, 'numel'):  # 张量
    #         total_size += data.numel()
    #     elif hasattr(data, 'shape'):  # 其他有形状的对象
    #         total_size += np.prod(data.shape) if hasattr(data.shape, '__len__') else 1
    #     return total_size
    # def get(self, idx: int):
    #     with open(self.raw_paths[idx], "rb") as handle:
    #         data = pickle.load(handle)

    #     # 获取当前 GPU 排名
    #     rank = int(os.environ.get("LOCAL_RANK", 0))
        
    #     # 特别监控 GPU 2
    #     if rank == 2:
    #         # 详细记录样本信息
    #         sample_info = {
    #             "idx": idx,
    #             "file_path": self.raw_paths[idx],
    #             "size_bytes": os.path.getsize(self.raw_paths[idx]),
    #             "timestamp": time.time()
    #         }
            
    #         # 计算数据大小
    #         sample_size = self.calculate_data_size(data)
    #         sample_info["data_size_elements"] = sample_size
            
    #         # 记录张量形状信息
    #         tensor_shapes = {}
    #         if isinstance(data, dict):
    #             for key, value in data.items():
    #                 if hasattr(value, 'shape'):
    #                     tensor_shapes[key] = value.shape
    #                 elif isinstance(value, (list, tuple)) and len(value) > 0 and hasattr(value[0], 'shape'):
    #                     tensor_shapes[key] = [v.shape for v in value]
    #         sample_info["tensor_shapes"] = tensor_shapes
            
    #         # 记录到文件
    #         with open(f"gpu2_sample_debug.log", "a") as f:
    #             f.write(json.dumps(sample_info) + "\n")
            
    #         # 如果样本特别大，打印警告
    #         if sample_size > 1e6:  # 100 万个元素
    #             log.warning(f"GPU2: 样本 {idx} 大小异常: {sample_size} 元素")
    #             for key, shape in tensor_shapes.items():
    #                 log.warning(f"  {key}: {shape}")

    #     if self._tfrecord_dir is not None:
    #         data["tfrecord_path"] = (
    #             self._tfrecord_dir / (data["scenario_id"] + ".tfrecords")
    #         ).as_posix()
    #     return data
