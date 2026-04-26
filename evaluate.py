import os
import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import DataLoader
import argparse
import time

# 假设这些是您需要的导入（根据您的实际文件调整）
from BMdataset import BoneMRIDataset  # 需要根据实际情况调整数据加载方式
from model import DeTNet_SCMRI  # 根据您的模型选择

class SimplePredictor:
    def __init__(self, args):
        self.device = torch.device("cuda" if args.cuda else "cpu")
        self.args = args
        
        # 加载模型
        self.model = DeTNet_SCMRI(args).to(self.device)
        self.model = nn.DataParallel(self.model)
        
        if args.model_path:
            self.model.load_state_dict(torch.load(args.model_path))
            print(f"Model loaded from {args.model_path}")
        
        self.model.eval()
    
    def predict_single(self, bone_data, mri_sag_data, mri_cor_data):
        """预测单个样本"""
        with torch.no_grad():
            # 数据预处理
            bone_data = bone_data.to(self.device).unsqueeze(0)  # 添加batch维度
            mri_sag_data = mri_sag_data.to(self.device).unsqueeze(0)
            mri_cor_data = mri_cor_data.to(self.device).unsqueeze(0)
            
            # 若包含vit，增加一个维度
            if 'vit' in self.args.exp_name:
                mri_sag_data = mri_sag_data.unsqueeze(1)
                mri_cor_data = mri_cor_data.unsqueeze(1)
            
            bone_data = bone_data.permute(0, 2, 1)
            
            # 前向传播
            logits = self.model(bone_data, mri_sag_data, mri_cor_data)
            probabilities = torch.softmax(logits, dim=1)
            pred_class = torch.argmax(probabilities, dim=1).item()
            
            return {
                'predicted_class': pred_class,
                'probabilities': probabilities.cpu().numpy()[0],
                'confidence': probabilities.max().item()
            }
    
    def predict_batch(self, data_loader):
        """预测批量数据"""
        all_predictions = []
        all_true_labels = []
        all_sample_names = []
        
        with torch.no_grad():
            for batch_idx, data in enumerate(data_loader):
                bone_data, mri_data, labels, sample_names = data
                
                # sag_Cor MRI两路
                data_bone, data_mri_sag, data_mri_cor, labels = (
                    bone_data.to(self.device), 
                    mri_data[0].to(self.device),
                    mri_data[1].to(self.device), 
                    labels.to(self.device).squeeze()
                )
                
                # 若包含vit，增加一个维度
                if 'vit' in self.args.exp_name:
                    data_mri_sag = data_mri_sag.unsqueeze(1)
                    data_mri_cor = data_mri_cor.unsqueeze(1)
                
                data_bone = data_bone.permute(0, 2, 1)
                
                # 前向传播
                logits = self.model(data_bone, data_mri_sag, data_mri_cor)
                probabilities = torch.softmax(logits, dim=1)
                pred_classes = torch.argmax(probabilities, dim=1).cpu().numpy()
                
                # 收集结果
                for i in range(len(pred_classes)):
                    all_predictions.append({
                        'sample_name': sample_names[i],
                        'true_label': labels[i].item() if len(labels.shape) > 0 else labels.item(),
                        'predicted_class': pred_classes[i],
                        'probabilities': probabilities[i].cpu().numpy(),
                        'confidence': probabilities[i].max().item()
                    })
                
                all_true_labels.extend(labels.cpu().numpy())
                all_sample_names.extend(sample_names)
        
        return all_predictions
    
    def predict_from_loader(self, data_loader):
        """直接从数据加载器预测"""
        return self.predict_batch(data_loader)

def create_custom_data_loader(data_dir, num_points=2048, batch_size=1):
    """创建自定义数据加载器"""
    # 这里需要根据您的数据格式实现
    # 假设您的BoneMRIDataset支持自定义路径
    dataset =  DataLoader(BoneMRIDataset(partition='test', num_points=num_points, orient='both'),
                            batch_size=batch_size, shuffle=False, drop_last=True)
    
    return DataLoader(
        dataset, 
        batch_size=batch_size,
        shuffle=False, 
        num_workers=0  # 预测时通常不需要多线程
    )

def main():
    # 预测设置
    parser = argparse.ArgumentParser(description='Bone MRI Classification Prediction')
    parser.add_argument('--model_path', type=str, required=True, help='Path to trained model')
    parser.add_argument('--data_dir', type=str, required=True, help='Directory containing data to predict')
    parser.add_argument('--exp_name', type=str, default='predict', help='Experiment name')
    parser.add_argument('--num_points', type=int, default=2048, help='Number of points')
    parser.add_argument('--batch_size', type=int, default=1, help='Batch size for prediction')
    parser.add_argument('--no_cuda', action='store_true', help='Disable CUDA')
    parser.add_argument('--output_file', type=str, default='predictions.csv', help='Output file for results')
    parser.add_argument('--dropout', type=float, default=0.5,
                        help='dropout rate')
    
    args = parser.parse_args()
    args.cuda = not args.no_cuda and torch.cuda.is_available()
    
    print(f"Prediction Settings:")
    print(f"  Model: {args.model_path}")
    print(f"  Data: {args.data_dir}")
    print(f"  Using CUDA: {args.cuda}")
    print(f"  Batch size: {args.batch_size}")
    
    # 初始化预测器
    predictor = SimplePredictor(args)
    
    # 创建数据加载器
    try:
        data_loader = create_custom_data_loader(
            data_dir=args.data_dir,
            num_points=args.num_points,
            batch_size=args.batch_size
        )
        print(f"Found {len(data_loader.dataset)} samples to predict")
    except Exception as e:
        print(f"Error creating data loader: {e}")
        print("Please ensure your data directory structure matches the expected format")
        return
    
    # 进行预测
    print("Starting prediction...")
    start_time = time.time()
    
    predictions = predictor.predict_from_loader(data_loader)
    
    end_time = time.time()
    print(f"Prediction completed in {end_time - start_time:.2f} seconds")
    
    # 输出结果
    print("\nPrediction Results:")
    print("=" * 80)
    print("Sample Name\tTrue Label\tPredicted\tConfidence\tCorrect")
    print("-" * 80)
    
    correct_count = 0
    for pred in predictions:
        is_correct = pred['true_label'] == pred['predicted_class']
        if is_correct:
            correct_count += 1
        
        true_label_str = "T1" if pred['true_label'] == 0 else "T2"
        pred_label_str = "T1" if pred['predicted_class'] == 0 else "T2"
        
        print(f"{pred['sample_name']}\t{true_label_str}\t\t{pred_label_str}\t\t{pred['confidence']:.4f}\t\t{'✓' if is_correct else '✗'}")
    
    # 计算准确率
    accuracy = correct_count / len(predictions) * 100
    print("-" * 80)
    print(f"Overall Accuracy: {accuracy:.2f}% ({correct_count}/{len(predictions)})")
    
    # 保存结果到文件
    import csv
    with open(args.output_file, 'w', newline='') as csvfile:
        fieldnames = ['sample_name', 'true_label', 'predicted_class', 'confidence', 'prob_class_0', 'prob_class_1', 'correct']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        
        writer.writeheader()
        for pred in predictions:
            writer.writerow({
                'sample_name': pred['sample_name'],
                'true_label': pred['true_label'],
                'predicted_class': pred['predicted_class'],
                'confidence': pred['confidence'],
                'prob_class_0': pred['probabilities'][0],
                'prob_class_1': pred['probabilities'][1],
                'correct': pred['true_label'] == pred['predicted_class']
            })
    
    print(f"\nDetailed results saved to: {args.output_file}")

if __name__ == "__main__":
    main()