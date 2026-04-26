# ACL-PNet

Official code for the paper: **ACL-PNet: Enhancing the Accuracy of Anterior Cruciate Ligament Injury Classification by Incorporating Point Cloud Data**

ACL-PNet is a multi-modal deep learning framework for ACL injury classification, fusing bone point cloud data with MRI volumetric data through cross-attention mechanisms.

## Architecture

The model (`DeTNet_SCMRI`) consists of two branches:

- **Bone branch**: PointNet++ processes 3D bone point clouds (2048 points) to extract a 256-dim feature vector
- **MRI branch**: 3D DenseNet processes sagittal and coronal MRI volumes (16×112×112) independently, producing two 128-dim feature vectors that are concatenated into a 256-dim MRI feature

The two branch features are fused via **cross-attention** (MRI as Query, bone as Key/Value), followed by a classifier head for binary classification (T1: intact / T2: injured).

```
Bone Point Cloud ──> PointNet++ ──> 256-dim ──┐
                                                 ├── Cross Attention ──> Classifier ──> T1/T2
MRI (Sag + Cor) ──> Dense3D × 2 ──> 256-dim ──┘
```

The codebase also includes alternative fusion strategies (concatenation, weighted sum) and alternative MRI encoders (3D Swin Transformer, 3D ViT, 3D ResNet, MRNet) that can be swapped in `model.py`.

## Installation

### Requirements

- Python 3.10
- PyTorch 1.12 + CUDA 11.3
- torchvision 0.13

### Dependencies

```
open3d
opencv-python
scikit-learn
scipy
einops
vit-pytorch
matplotlib
pillow
tqdm
```

### Setup

```bash
# 1. Create conda environment
conda create -n acl_pnet python=3.10
conda activate acl_pnet

# 2. Install PyTorch (match your CUDA version, here CUDA 11.3)
conda install pytorch==1.12.0 torchvision==0.13.0 cudatoolkit=11.3 -c pytorch

# 3. Install Python dependencies
pip install open3d opencv-python scikit-learn scipy einops vit-pytorch matplotlib pillow tqdm

# 4. Build PointNet++ CUDA extensions
cd pointnet2_ops_lib
pip install .
cd ..
```

## Data Preparation

### Directory Structure

Organize your data as follows:

```
data/
├── bone_pointclouds/          # Bone point cloud .ply files
│   ├── PID_2048.ply           # Named as {patient_id}_{num_points}.ply
│   └── ...
├── mri_volumes/               # MRI volume .npy files
│   ├── sag_PID.npy            # Sagittal view, shape: (12, 112, 112)
│   ├── cor_PID.npy            # Coronal view, shape: (16, 112, 112)
│   └── ...
└── label_train.txt            # Training labels
└── label_test.txt             # Test labels
```

### Label Files

Each label file (`label_train.txt` / `label_test.txt`) contains one sample per line:

```
patient_id    t1
patient_id    t2
...
```

Where `t1` = intact (label 0), `t2` = injured (label 1). Fields are tab-separated.

### Configuring Data Paths

Set data paths via environment variables:

```bash
export BONE_DATA_DIR=/path/to/bone_pointclouds
export MRI_DATA_DIR=/path/to/mri_volumes
```

Or pass them directly when creating the dataset in code:

```python
from BMdataset import BoneMRIDataset
dataset = BoneMRIDataset(
    num_points=2048,
    partition='train',
    orient='both',
    bone_data_dir='/path/to/bone_pointclouds',
    mri_data_dir='/path/to/mri_volumes'
)
```

## Training

```bash
python train.py \
    --exp_name acl_pnet \
    --checkpoint_path ./checkpoints \
    --batch_size 4 \
    --test_batch_size 4 \
    --epochs 250 \
    --lr 0.0001 \
    --dropout 0.5 \
    --num_points 2048 \
    --eval False
```

### Key Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--exp_name` | `exp` | Experiment name (used for checkpoint directory) |
| `--checkpoint_path` | `""` | Directory to save checkpoints and logs |
| `--batch_size` | 4 | Training batch size |
| `--test_batch_size` | 4 | Test batch size |
| `--epochs` | 250 | Number of training epochs |
| `--lr` | 0.0001 | Learning rate |
| `--dropout` | 0.5 | Dropout rate |
| `--num_points` | 2048 | Number of points per bone sample |
| `--eval` | True | If True, run evaluation only; if False, train |
| `--model_path` | `""` | Path to pretrained model (for evaluation) |
| `--use_sgd` | False | Use SGD instead of Adam |

## Evaluation

```bash
python train.py \
    --exp_name acl_pnet \
    --checkpoint_path ./checkpoints \
    --model_path ./checkpoints/acl_pnet/models/model_best.t7 \
    --eval True \
    --num_points 2048
```

Evaluation metrics include accuracy, AUC, sensitivity, specificity, precision, and F1 score. When misclassifications occur, Grad-CAM visualizations are automatically generated under `checkpoints/<exp_name>/grad_cam_visualizations/`.

## Inference

Use `evaluate.py` for standalone prediction:

```bash
python evaluate.py \
    --model_path ./checkpoints/acl_pnet/models/model_best.t7 \
    --data_dir ./data \
    --exp_name acl_pnet \
    --output_file predictions.csv
```

## Project Structure

```
ACL-PNet/
├── train.py                 # Main training & evaluation entry point
├── evaluate.py              # Standalone inference script
├── model.py                 # Model definitions (DeTNet, DeTNet_SCMRI, Dense3D, Pct, etc.)
├── BMdataset.py             # Dataset loader for bone point clouds + MRI volumes
├── util.py                  # Loss function, logging utility, point cloud operations
├── pointnet2_utils.py       # PointNet++ set abstraction modules
├── resnet.py                # 3D ResNet implementation
├── swin_trans_model.py      # 3D Swin Transformer implementation
└── pointnet2_ops_lib/       # CUDA-accelerated PointNet++ operations
    ├── setup.py
    ├── pointnet2_ops/
    │   ├── __init__.py
    │   ├── pointnet2_utils.py
    │   ├── pointnet2_modules.py
    │   ├── _version.py
    │   └── _ext-src/        # CUDA/C++ source code
    └── MANIFEST.in
```

## License

This project is released under the MIT License.
