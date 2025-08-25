import pickle, os
import numpy as np
from tqdm import tqdm 
import concurrent.futures

motion_root = '/data1/zzy/MMSim/data/waymo_processed/training'
lidar_root = '/data1/zzy/Pointcept/data/waymo_motion/training'
#out_dir = '/data1/zzy/MMSim/data/waymo_processed/validation_lidar'


def process(scenario):
    scenario = scenario[:-4]
    lidar_dir = os.path.join(lidar_root,scenario)
    if not os.path.exists(lidar_dir):
        print(scenario)
        return
    folder = os.listdir(lidar_dir)[0]
    if not os.path.exists(os.path.join(lidar_dir,folder,'coord.npy')):
        return
    coord = np.load(os.path.join(lidar_dir,folder,'coord.npy'))
    feature = np.load(os.path.join(lidar_dir,folder,'feature.npy'))
    with open(os.path.join(motion_root,scenario+'.pkl'),'rb') as f:
        motion_data = pickle.load(f)
    motion_data['lidar'] = {'coord':coord,'feature':feature}
        
    with open(os.path.join(motion_root,scenario+'.pkl'),'wb') as f:
        pickle.dump(motion_data,f)
        
    os.remove(os.path.join(lidar_dir,folder,'coord.npy'))
    os.remove(os.path.join(lidar_dir,folder,'feature.npy'))
    #break
        

def process_files_in_directory(motion_root):

    scenarios = os.listdir(motion_root)
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as executor:
        futures = [executor.submit(process, scenario) for scenario in scenarios]

        for future in concurrent.futures.as_completed(futures):
            try:
                future.result() 
            except Exception as e:
                print(f"Error in future: {e}")

if __name__ == "__main__":

    process_files_in_directory(motion_root)