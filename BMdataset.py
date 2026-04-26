from torch.utils.data import Dataset
import os
import numpy as np
import open3d as o3d

def load_both_data(partition, num_points, orient, bone_data_dir=None, mri_data_dir=None):
    BONE_DATA_DIR = bone_data_dir or os.environ.get('BONE_DATA_DIR', './data/bone_pointclouds')
    MRI_DATA_DIR = mri_data_dir or os.environ.get('MRI_DATA_DIR', './data/mri_volumes')
    all_label = []
    all_ply_path = []
    all_npy_path = []

    # 根据partition从对应的label_{partition}.txt中读取标签
    with open(f'../utils/label_{partition}.txt', 'r') as file:
        for line in file:
            pid, label = line.strip('\t').split()
            # 两个路径确保存在，才加载数据
            ply_path = os.path.join(BONE_DATA_DIR, '%s_%d.ply' %(pid, num_points))
            if orient == 'both':
                npy_path = []
                for i in ['sag', 'cor']:
                    npy_path.append(os.path.join(MRI_DATA_DIR, f'{i}_{pid}.npy'))
                if not os.path.exists(npy_path[-1]) or not os.path.exists(ply_path) or not os.path.exists(npy_path[0]):
                    continue
            else:
                npy_path = os.path.join(MRI_DATA_DIR, f'{orient}_{pid}.npy')
                if not os.path.exists(ply_path) or not os.path.exists(npy_path):
                    continue
            all_ply_path.append(ply_path)
            all_npy_path.append(npy_path)

            # 读取标签
            if label == 't1':
                label = 0
            elif label == 't2':
                label = 1
            else:
                raise Exception('label error')

            all_label.append(label)
    return all_ply_path, all_npy_path, all_label

class BoneMRIDataset(Dataset):
    def __init__(self, num_points, partition='train', orient='both', bone_data_dir=None, mri_data_dir=None):
        self.bone_data, self.mri_data, self.label = load_both_data(partition, num_points, orient, bone_data_dir, mri_data_dir)
        self.num_points = num_points
        self.partition = partition     
        self.orient = orient 

        # 20250908 返回样本名称用于获取分类分歧数据
        # 保存样本名称（从路径中提取）
        self.sample_names = []
        for ply_path in self.bone_data:
            # 从路径中提取样本名称，例如：/path/to/12345_2048.ply -> 12345
            sample_name = os.path.basename(ply_path).split('_')[0]
            self.sample_names.append(sample_name)

    def __getitem__(self, item):
        bone_data_path = self.bone_data[item]
        mri_data_path = self.mri_data[item]
        sample_name = self.sample_names[item]  # 获取样本名称
        bone_data = o3d.io.read_point_cloud(bone_data_path)
        bone_data = np.array(bone_data.points)
        if self.orient == 'both':
            mri_data = []
            for path in mri_data_path:
                temp_data = np.load(path)
                if 'cor' in path:
                # 两端补0 12-112-112 --> 16-112-112
                    temp_data = np.concatenate([np.zeros((2, 112, 112)), temp_data, np.zeros((2, 112, 112))], axis=0)
                mri_data.append(temp_data)
        else:
            mri_data = np.load(mri_data_path)
        # 有一些点云的点数不够2048(2047等)，补0
        if bone_data.shape[0] < self.num_points:
            bone_data = np.concatenate([bone_data, np.zeros((self.num_points - bone_data.shape[0], 3))], axis=0)
        # 转为float32
        bone_data = bone_data.astype('float32')
        if self.orient == 'both':
            mri_data = [mri_data[0].astype('float32'), mri_data[1].astype('float32')]
        else:
            mri_data = mri_data.astype('float32')
        return bone_data, mri_data, self.label[item], sample_name  # 返回样本名称

    def __len__(self):
        return len(self.bone_data)


if __name__ == '__main__':
    train = BoneMRIDataset(2048, 'train', 'sag',
                           bone_data_dir='./data/bone_pointclouds',
                           mri_data_dir='./data/mri_volumes')
    test = BoneMRIDataset(2048, 'test', 'sag',
                          bone_data_dir='./data/bone_pointclouds',
                          mri_data_dir='./data/mri_volumes')
    print(len(train))
    print(len(test))
    for bone_data, mri_data, label in train:
        if bone_data.shape[0] < 2048:
            print('error')
            print(bone_data.shape)
