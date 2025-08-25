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
import pickle

scenario_ids = []
motion_dir_name = '/data1/zzy/MMSim/data/waymo_processed/training'
camera_dir_name = '/data0/datasets/waymo_open_dataset_motion_v_1_3_0/lidar_and_camera/training'
camera_names = ['FRONT','FRONT_LEFT','FRONT_RIGHT','SIDE_LEFT','SIDE_RIGHT','REAR_LEFT','REAR','REAR_RIGHT']


#for file in tqdm(os.listdir(dir_name)):
    
def process(file):
    motion_file_path = os.path.join(motion_dir_name, file)
    camera_file_path = os.path.join(camera_dir_name, file.replace('pkl','tfrecord'))
    
    if not os.path.exists(camera_file_path):
        print('!')
        return
    
    dataset = tf.data.TFRecordDataset(camera_file_path, compression_type='', num_parallel_reads=1)
    data = next(iter(dataset))
    womd_camera_scenario = scenario_pb2.Scenario.FromString(data.numpy())
    camera_tokens = []
    frame_camera_tokens = womd_camera_scenario.frame_camera_tokens
    for frame_camera_token in frame_camera_tokens:
        camera_token = {}
        for camera, token in zip(camera_names,frame_camera_token.camera_tokens):
            camera_token[camera] = np.array(token.tokens)
        camera_tokens.append(camera_token)
    
    with open(motion_file_path,'rb') as f:
        motion_data = pickle.load(f)
    motion_data['camera_tokens'] = camera_tokens
    with open(motion_file_path,'wb') as f:
        pickle.dump(motion_data, f)   
    
   

def process_files_in_directory(motion_dir_name):

    file_names =  os.listdir(motion_dir_name)
    with concurrent.futures.ThreadPoolExecutor(max_workers=64) as executor:
        futures = [executor.submit(process, file_name) for file_name in file_names]

        for future in concurrent.futures.as_completed(futures):
            try:
                future.result() 
            except Exception as e:
                print(f"Error in future: {e}")

if __name__ == "__main__":

    process_files_in_directory(motion_dir_name)