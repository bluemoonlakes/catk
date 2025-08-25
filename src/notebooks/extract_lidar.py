import os
from typing import List, Dict, Tuple, Optional, Any
import numpy as np
import tensorflow as tf
from waymo_open_dataset import dataset_pb2
from waymo_open_dataset.protos import scenario_pb2
from waymo_open_dataset.protos import compressed_lidar_pb2
from waymo_open_dataset.utils import womd_lidar_utils
from tqdm import tqdm
import concurrent.futures

scenario_ids = []
dir_name = '/data0/datasets/waymo_open_dataset_motion_v_1_3_0/scenario/validation'
lidar_dir_name = '/data0/datasets/waymo_open_dataset_motion_v_1_3_0/lidar_and_camera/validation'
out_dir = '/data1/zzy/Pointcept/data/waymo_motion/validation'


def _get_laser_calib(
    frame_lasers: compressed_lidar_pb2.CompressedFrameLaserData,
    laser_name: dataset_pb2.LaserName.Name):
    for laser_calib in frame_lasers.laser_calibrations:
        if laser_calib.name == laser_name:
            return laser_calib
    return None

#for file in tqdm(os.listdir(dir_name)):
    
def process(file):
    file_path = os.path.join(dir_name, file)
    dataset = tf.data.TFRecordDataset(file_path, compression_type='', num_parallel_reads=8)
    for cnt, data in enumerate(dataset):
        scenario = scenario_pb2.Scenario()   
        scenario.ParseFromString(bytearray(data.numpy()))
        lidar_file = os.path.join(lidar_dir_name, scenario.scenario_id+'.tfrecord')
        if not os.path.exists(lidar_file):
            continue
        os.makedirs(os.path.join(out_dir,scenario.scenario_id),exist_ok=True)
        dataset = tf.data.TFRecordDataset(lidar_file, compression_type='')
        data = next(iter(dataset))
        womd_lidar_scenario = scenario_pb2.Scenario.FromString(data.numpy())
        scenario_augmented = womd_lidar_utils.augment_womd_scenario_with_lidar_points(
    scenario, womd_lidar_scenario)
        #assert len(scenario_augmented.timestamps_seconds) == len(scenario_augmented.compressed_frame_laser_data)
        timestamp = scenario_augmented.timestamps_seconds[10]
        frame_lasers = scenario_augmented.compressed_frame_laser_data[10]
        points_xyz_list = []
        points_feature_list = []
        frame_pose = np.reshape(np.array(frame_lasers.pose.transform),(4, 4))
        for laser in frame_lasers.lasers:
            if laser.name == dataset_pb2.LaserName.TOP:    
                c = _get_laser_calib(frame_lasers, laser.name)
                (points_xyz, points_feature, points_xyz_return2, points_feature_return2) = womd_lidar_utils.extract_top_lidar_points(laser, frame_pose, c)
            else:
                c = _get_laser_calib(frame_lasers, laser.name)
                (points_xyz, points_feature, points_xyz_return2,points_feature_return2) = womd_lidar_utils.extract_side_lidar_points(laser, c)
            points_xyz_list.append(points_xyz.numpy())
            points_xyz_list.append(points_xyz_return2.numpy())
            points_feature_list.append(points_feature.numpy())
            points_feature_list.append(points_feature_return2.numpy())
        points_xyz_all = np.concatenate(points_xyz_list, axis=0)
        points_feature_all = np.concatenate(points_feature_list, axis=0)  
        os.makedirs(os.path.join(out_dir,scenario.scenario_id,str(int(timestamp*1e6))),exist_ok=True)
        np.save(os.path.join(out_dir,scenario.scenario_id,str(int(timestamp*1e6)),'coord.npy'),points_xyz_all)      
        np.save(os.path.join(out_dir,scenario.scenario_id,str(int(timestamp*1e6)),'pose.npy'),points_xyz_all)
        np.save(os.path.join(out_dir,scenario.scenario_id,str(int(timestamp*1e6)),'feature.npy'),points_feature_all)
        

def process_files_in_directory(dir_name):

    file_names =  os.listdir(dir_name)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
        futures = [executor.submit(process, file_name) for file_name in file_names]

        for future in concurrent.futures.as_completed(futures):
            try:
                future.result() 
            except Exception as e:
                print(f"Error in future: {e}")

if __name__ == "__main__":

    process_files_in_directory(dir_name)