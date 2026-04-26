from __future__ import print_function
import os
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from BMdataset import BoneMRIDataset 
from model import DeTNet, DeTNet_SCMRI
import numpy as np
from torch.utils.data import DataLoader
from util import cal_loss, IOStream
import sklearn.metrics as metrics
from tqdm import tqdm
import sys
import time 

# 250908 grad-cam
# 在现有的import后面添加
import cv2
import matplotlib.pyplot as plt
from matplotlib import cm
from PIL import Image
from model import GradCAM,RobustGradCAM

def _init_():
    if not os.path.exists(args.checkpoint_path):
        os.makedirs(args.checkpoint_path)
    if not os.path.exists(args.checkpoint_path + '/' +args.exp_name):
        os.makedirs(args.checkpoint_path + '/' +args.exp_name)
    if not os.path.exists(args.checkpoint_path + '/' +args.exp_name+'/'+'models'):
        os.makedirs(args.checkpoint_path + '/' +args.exp_name+'/'+'models')
    os.system('cp train.py' + ' ' + args.checkpoint_path + '/' + args.exp_name+'/'+'main.py.backup')
    os.system('cp model.py' + ' ' + args.checkpoint_path + '/' + args.exp_name + '/' + 'model.py.backup')
    os.system('cp util.py' + ' ' + args.checkpoint_path + '/' + args.exp_name + '/' + 'util.py.backup')

def train(args, io):
    train_loader = DataLoader(BoneMRIDataset(partition='train', num_points=args.num_points, orient='both'), num_workers=8,
                            batch_size=args.batch_size, shuffle=True, drop_last=True)
    test_loader = DataLoader(BoneMRIDataset(partition='test', num_points=args.num_points, orient='both'), num_workers=8,
                            batch_size=args.test_batch_size, shuffle=True, drop_last=True)
    print('total train length: \t', len(train_loader) * args.batch_size)
    print('total test length: \t', len(test_loader) * args.test_batch_size)

    device = torch.device("cuda" if args.cuda else "cpu")

    # model = DeTNet(args).to(device)
    model = DeTNet_SCMRI(args).to(device)
    print(str(model))
    model = nn.DataParallel(model)

    if args.use_sgd == True:
        print("Use SGD")
        opt = optim.SGD(model.parameters(), lr=args.lr*100, momentum=args.momentum, weight_decay=5e-4)
    else:
        print("Use Adam")
        opt = optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)

    scheduler = CosineAnnealingLR(opt, args.epochs, eta_min=args.lr)
    
    criterion = cal_loss
    best_test_acc = 0

    for epoch in range(args.epochs):
        # scheduler.step()
        train_loss = 0.0
        count = 0.0
        model.train()
        train_pred = []
        train_true = []
        idx = 0
        total_time = 0.0
        train_bar = tqdm(train_loader, file=sys.stdout)
        for _, trdata in enumerate(train_bar):
            bone_data, mri_data, label,_ = trdata
            # sag_Cor MRI两路
            data_bone, data_mri_sag, data_mri_cor, label = bone_data.to(device), mri_data[0].to(device),mri_data[1].to(device), label.to(device).squeeze()
            # 若包含vit，增加一个维度
            if 'vit' in args.exp_name:
                data_mri_sag = data_mri_sag.unsqueeze(1)
                data_mri_cor = data_mri_cor.unsqueeze(1)
            # sag MRI一路
            # data_bone, data_mri, label = bone_data.to(device), mri_data.to(device), label.to(device).squeeze()
            # 若包含vit，增加一个维度
            # if 'vit' in args.exp_name:
            #     data_mri = data_mri.unsqueeze(1)
            data_bone = data_bone.permute(0, 2, 1)
            batch_size = data_bone.size()[0]
            opt.zero_grad()

            start_time = time.time()
            # MRI两路
            logits = model(data_bone, data_mri_sag, data_mri_cor)
            # MRI一路
            # logits = model(data_bone, data_mri)
            loss = criterion(logits, label)
            loss.backward()
            opt.step()
            end_time = time.time()
            total_time += (end_time - start_time)
            
            preds = logits.max(dim=1)[1]
            count += batch_size
            train_loss += loss.item() * batch_size
            train_true.append(label.cpu().numpy())
            train_pred.append(preds.detach().cpu().numpy())
            idx += 1
            
        print ('train total time is',total_time)
        train_true = np.concatenate(train_true)
        train_pred = np.concatenate(train_pred)
        outstr = 'Train %d, loss: %.6f, train acc: %.6f, train avg acc: %.6f' % (epoch,
                                                                                train_loss*1.0/count,
                                                                                metrics.accuracy_score(
                                                                                train_true, train_pred),
                                                                                metrics.balanced_accuracy_score(
                                                                                train_true, train_pred))
        io.cprint(outstr)

        ####################
        # Test
        ####################

        # 清空CUDA缓存
        torch.cuda.empty_cache()

        test_loss = 0.0
        count = 0.0
        model.eval()
        test_pred = []
        test_true = []
        total_time = 0.0
        test_bar = tqdm(test_loader, file=sys.stdout)
        for _, tedata in enumerate(test_bar):
            bone_data, mri_data, label = tedata
            # if 'vit' in args.exp_name:
            #     mri_data = mri_data.unsqueeze(1)
            # sag_Cor MRI两路
            data_bone, data_mri_sag, data_mri_cor, label = bone_data.to(device), mri_data[0].to(device),mri_data[1].to(device), label.to(device).squeeze()
            # 若包含vit，增加一个维度
            if 'vit' in args.exp_name:
                data_mri_sag = data_mri_sag.unsqueeze(1)
                data_mri_cor = data_mri_cor.unsqueeze(1)
            # sag MRI一路
            # data_bone, data_mri, label = bone_data.to(device), mri_data.to(device), label.to(device).squeeze()
            # 若包含vit，增加一个维度
            # if 'vit' in args.exp_name:
            #     data_mri = data_mri.unsqueeze(1)
            data_bone = data_bone.permute(0, 2, 1)
            batch_size = bone_data.size()[0]
            start_time = time.time()
            # MRI两路
            logits = model(data_bone, data_mri_sag, data_mri_cor)
            # MRI一路
            # logits = model(data_bone, data_mri)
            end_time = time.time()
            total_time += (end_time - start_time)
            loss = criterion(logits, label)
            preds = logits.max(dim=1)[1]
            count += batch_size
            test_loss += loss.item() * batch_size
            if args.test_batch_size == 1:
                test_true.append([label.cpu().numpy()])
                test_pred.append([preds.detach().cpu().numpy()])
            else:
                test_true.append(label.cpu().numpy())
                test_pred.append(preds.detach().cpu().numpy())
        print ('test total time is', total_time)
        test_true = np.concatenate(test_true)
        test_pred = np.concatenate(test_pred)
        # all need metrics: acc auc sens spec f1 fnr fpr
        test_acc = metrics.accuracy_score(test_true, test_pred)
        test_sens = metrics.recall_score(test_true, test_pred, average='macro')
        test_spec = metrics.recall_score(test_true, test_pred, average='macro', pos_label=0)
        test_f1 = metrics.f1_score(test_true, test_pred, average='macro')
        avg_per_class_acc = metrics.balanced_accuracy_score(test_true, test_pred)
        outstr = 'Test %d, loss: %.6f, test acc: %.6f, test avg acc: %.6f \
                    test sens: %.6f, test spec: %.6f, test f1: %.6f' % (epoch,
                                                                            test_loss*1.0/count,
                                                                            test_acc,
                                                                            avg_per_class_acc,
                                                                            test_sens,
                                                                            test_spec,
                                                                            test_f1)
        io.cprint(outstr)
        if test_acc >= best_test_acc:
            io.cprint('Best checkpoint\n ' + outstr)
            best_test_acc = test_acc
            torch.save(model.state_dict(), '%s/%s/models/model_best.t7' % (args.checkpoint_path, args.exp_name))

        # after each epoch, adjust the learning rate
        scheduler.step()

# 手动混淆矩阵计算特异度spec
def specificityCalc(Predictions, Labels):
    MCM = metrics.confusion_matrix(Labels, Predictions)
    tn_sum = MCM[0, 0]
    fp_sum = MCM[0, 1]

    tp_sum = MCM[1, 1]
    fn_sum = MCM[1, 0]

    Condition_negative = tn_sum + fp_sum + 1e-6

    Specificity = tn_sum / Condition_negative
    Sensitivity = tp_sum / (tp_sum + fn_sum + 1e-6)

    return Specificity, Sensitivity

def test(args, io):

    # 修改测试数据加载，添加样本名称
    test_loader = DataLoader(BoneMRIDataset(partition='test', num_points=args.num_points, orient='both'),
                            batch_size=args.test_batch_size, shuffle=False, drop_last=True)

    device = torch.device("cuda" if args.cuda else "cpu")

    model = DeTNet_SCMRI(args).to(device)
    model = nn.DataParallel(model)
    
    model.load_state_dict(torch.load(args.model_path))
    model = model.eval()
    

    # 在测试函数开始处调用
    layer_shapes = debug_model_layers(model, io, device=device)

    good_layers = select_target_layers(layer_shapes, io)

    # 使用调试推荐的目标层
    if good_layers:
        # 为DenseNet选择前几个推荐层
        densenet_layers = [layer for layer in good_layers if 'densenet' in layer[0]]
        pointnet_layers = [layer for layer in good_layers if 'pct' in layer[0]]
        
        if densenet_layers:
            # target_layer_densenet = densenet_layers[0][0]  # 选择空间尺寸最大的
            target_layer_densenet = "module.densenet.features.denseblock1.denselayer24.conv1"
            io.cprint(f"Selected DenseNet target layer: {target_layer_densenet}")
        else:
            target_layer_densenet = "module.densenet.features.denseblock1.denselayer24.conv1"  # 默认
        
        if pointnet_layers:
            target_layer_pointnet = pointnet_layers[0][0]  # 选择空间尺寸最大的
            io.cprint(f"Selected PointNet target layer: {target_layer_pointnet}")
        else:
            target_layer_pointnet = "module.pct.conv1"  # 默认
    else:
        # 备用选择
        target_layer_densenet = "module.densenet.features.denseblock1.denselayer24.conv1"  # 第一个卷积层
        target_layer_pointnet = "module.pct.conv1"  # 第一个卷积层

        
    test_true = []
    test_pred = []
    test_for_auc = []
    wrong_predictions = []  # 存储错误预测的信息
    all_sample_names = []   # 存储所有样本名称
    all_bone_data = []      # 存储bone数据用于可视化
    all_mri_sag_data = []   # 存储MRI sag数据用于可视化
    all_mri_cor_data = []   # 存储MRI cor数据用于可视化

    # 首先收集所有测试数据和结果
    test_bar = tqdm(test_loader, file=sys.stdout)
    for batch_idx, tedata in enumerate(test_bar):
        bone_data, mri_data, label, sample_names = tedata
        
        # 保存原始数据用于后续可视化
        all_bone_data.append(bone_data)
        all_mri_sag_data.append(mri_data[0])
        all_mri_cor_data.append(mri_data[1])
        all_sample_names.extend(sample_names)
        
        # sag_Cor MRI两路
        data_bone, data_mri_sag, data_mri_cor, label = bone_data.to(device), mri_data[0].to(device), mri_data[1].to(device), label.to(device).squeeze()
        
        if 'vit' in args.exp_name:
            data_mri_sag = data_mri_sag.unsqueeze(1)
            data_mri_cor = data_mri_cor.unsqueeze(1)
            
        data_bone = data_bone.permute(0, 2, 1)
        
        # MRI两路
        logits = model(data_bone, data_mri_sag, data_mri_cor)
        pred_for_auc = nn.functional.softmax(logits, dim=1)
        preds = logits.max(dim=1)[1] 
        
        # 记录错误预测
        if args.test_batch_size == 1:
            if preds.item() == label.item():
                wrong_predictions.append({
                    'sample_name': sample_names[0],
                    'true_label': label.item(),
                    'pred_label': preds.item(),
                    'confidence': pred_for_auc[0].max().item(),
                    'batch_idx': batch_idx
                })
            test_true.append([label.cpu().numpy()])
            test_pred.append([preds.detach().cpu().numpy()])
            test_for_auc.append(pred_for_auc[:, 1].detach().cpu().numpy())
        else:
            for i in range(len(preds)):
                if preds[i].item() == label[i].item():
                    wrong_predictions.append({
                        'sample_name': sample_names[i],
                        'true_label': label[i].item(),
                        'pred_label': preds[i].item(),
                        'confidence': pred_for_auc[i].max().item(),
                        'batch_idx': batch_idx,
                        'sample_idx': i
                    })
            test_true.append(label.cpu().numpy())
            test_pred.append(preds.detach().cpu().numpy())
            test_for_auc.append(pred_for_auc[:, 1].detach().cpu().numpy())

    # 合并结果
    if args.test_batch_size == 1:
        test_true = np.concatenate(test_true).flatten()
        test_pred = np.concatenate(test_pred).flatten()
    else:
        test_true = np.concatenate(test_true)
        test_pred = np.concatenate(test_pred)
    
    test_for_auc = np.concatenate(test_for_auc)
    
    # 输出错误预测的详细信息
    io.cprint("\n" + "="*60)
    io.cprint("WRONG PREDICTIONS ANALYSIS")
    io.cprint("="*60)
    
    if wrong_predictions:
        io.cprint(f"Total wrong predictions: {len(wrong_predictions)}")
        io.cprint(f"Error rate: {len(wrong_predictions)/len(test_true)*100:.2f}%")
        
        # 按样本名称排序
        wrong_predictions.sort(key=lambda x: x['sample_name'])
        
        io.cprint("\nDetailed wrong predictions:")
        io.cprint("Sample Name\tTrue Label\tPred Label\tConfidence")
        io.cprint("-" * 50)
        
        for wrong in wrong_predictions:
            true_label_str = "T1" if wrong['true_label'] == 0 else "T2"
            pred_label_str = "T1" if wrong['pred_label'] == 0 else "T2"
            io.cprint(f"{wrong['sample_name']}\t{true_label_str}\t\t{pred_label_str}\t\t{wrong['confidence']:.4f}")
        
        # 统计错误类型
        t1_to_t2 = sum(1 for w in wrong_predictions if w['true_label'] == 0 and w['pred_label'] == 1)
        t2_to_t1 = sum(1 for w in wrong_predictions if w['true_label'] == 1 and w['pred_label'] == 0)
        
        io.cprint(f"\nError type analysis:")
        io.cprint(f"T1 misclassified as T2: {t1_to_t2}")
        io.cprint(f"T2 misclassified as T1: {t2_to_t1}")
        
        # 保存错误预测到文件
        error_file = os.path.join(args.checkpoint_path, args.exp_name, 'wrong_predictions.txt')
        with open(error_file, 'w') as f:
            f.write("Sample Name,True Label,Pred Label,Confidence\n")
            for wrong in wrong_predictions:
                f.write(f"{wrong['sample_name']},{wrong['true_label']},{wrong['pred_label']},{wrong['confidence']:.4f}\n")
        
        io.cprint(f"\nWrong predictions saved to: {error_file}")
        
        
        # ==================== Grad-CAM 可视化 ====================
        io.cprint("\n" + "="*60)
        io.cprint("GRAD-CAM VISUALIZATION FOR WRONG PREDICTIONS")
        io.cprint("="*60)
        
        # 创建可视化目录
        vis_dir = os.path.join(args.checkpoint_path, args.exp_name, 'grad_cam_visualizations')
        os.makedirs(vis_dir, exist_ok=True)
        
        # 在测试函数中的Grad-CAM部分修改如下：
        grad_cam_densenet = RobustGradCAM(model, target_layer_densenet)
        #grad_cam_pointnet = GradCAM(model, target_layer_pointnet)

        # 只对前几个错误预测进行可视化，避免太多
        num_visualize = min(200, len(wrong_predictions))  # 减少数量以便调试
        io.cprint(f"Generating Grad-CAM visualizations for first {num_visualize} wrong predictions...")

        for i, wrong in enumerate(wrong_predictions[:num_visualize]):
            try:
                # 获取对应的数据
                batch_idx = wrong['batch_idx']
                if args.test_batch_size == 1:
                    bone_data = all_bone_data[batch_idx].to(device)
                    mri_sag_data = all_mri_sag_data[batch_idx].to(device)
                    mri_cor_data = all_mri_cor_data[batch_idx].to(device)
                else:
                    sample_idx = wrong['sample_idx']
                    bone_data = all_bone_data[batch_idx][sample_idx].unsqueeze(0).to(device)
                    mri_sag_data = all_mri_sag_data[batch_idx][sample_idx].unsqueeze(0).to(device)
                    mri_cor_data = all_mri_cor_data[batch_idx][sample_idx].unsqueeze(0).to(device)
                
                # 预处理数据
                bone_data = bone_data.permute(0, 2, 1)
                if 'vit' in args.exp_name:
                    mri_sag_data = mri_sag_data.unsqueeze(1)
                    mri_cor_data = mri_cor_data.unsqueeze(1)
                
                # 生成Grad-CAM并添加调试
                io.cprint(f"Generating CAM for {wrong['sample_name']}...")
                
                # cam_densenet_sag = grad_cam_densenet.generate_cam(
                #     (bone_data, mri_sag_data, mri_cor_data), 
                #     target_class=wrong['true_label']
                # )
                # io.cprint(f"DenseNet CAM shape: {cam_densenet_sag.shape if hasattr(cam_densenet_sag, 'shape') else 'scalar'}")
                
                # cam_densenet_cor = grad_cam_densenet.generate_cam(
                #     (bone_data, mri_sag_data, mri_cor_data), 
                #     target_class=wrong['true_label']
                # )
                # io.cprint(f"DenseNet COR CAM shape: {cam_densenet_cor.shape if hasattr(cam_densenet_cor, 'shape') else 'scalar'}")
                
                cams_mri = grad_cam_densenet.generate_cam(
                    (bone_data, mri_sag_data, mri_cor_data), 
                    target_class=wrong['true_label']
                )
                
                # 因为 forward 函数里先写了 x2(Sag) 再写了 x3(Cor)
                # 所以 cams_mri[0] 是 Sagittal，cams_mri[1] 是 Coronal
                cam_densenet_sag = cams_mri[0]
                cam_densenet_cor = cams_mri[1]

                cam_pointnet=None
                # cam_pointnet = grad_cam_pointnet.generate_cam(
                #     (bone_data, mri_sag_data, mri_cor_data), 
                #     target_class=wrong['true_label']
                # )
                # io.cprint(f"PointNet CAM shape: {cam_pointnet.shape if hasattr(cam_pointnet, 'shape') else 'scalar'}")
                
                # 准备可视化


                # 保存可视化结果
                _save_grad_cam_visualizations(
                    mri_sag_data, mri_cor_data, bone_data,
                    cam_densenet_sag, cam_densenet_cor, cam_pointnet,
                    wrong['true_label'], wrong['pred_label'],
                    wrong['sample_name'], vis_dir, i
                )
                
                io.cprint(f"Successfully generated Grad-CAM for {wrong['sample_name']}")
                
            except Exception as e:
                io.cprint(f"Error generating Grad-CAM for {wrong['sample_name']}: {str(e)}")
                import traceback
                io.cprint(f"Traceback: {traceback.format_exc()}")
        
        # 移除钩子
        grad_cam_densenet.remove_hooks()
        #grad_cam_pointnet.remove_hooks()
        
    else:
        io.cprint("All predictions are correct! 🎉")
    
    # 原有的性能指标计算
    test_acc = metrics.accuracy_score(test_true, test_pred)
    test_auc = metrics.roc_auc_score(test_true, test_for_auc, average='macro', multi_class='ovo')
    test_precision = metrics.precision_score(test_true, test_pred, average='macro')
    test_recall = metrics.recall_score(test_true, test_pred, average='macro')
    test_spec, test_sens = specificityCalc(test_pred, test_true)
    test_f1 = metrics.f1_score(test_true, test_pred, average='macro')
    avg_per_class_acc = metrics.balanced_accuracy_score(test_true, test_pred)
    
    outstr = 'Test :: test acc: %.6f,test auc: %.6f, test avg acc: %.6f, test precision: %.6f, \
        test recall(sens): %.6f,test sens: %.6f, test spec: %.6f, test f1: %.6f'%(test_acc,test_auc, avg_per_class_acc, test_precision, test_recall,test_sens,test_spec, test_f1)
    io.cprint(outstr)

# grad-cam评估
def _save_grad_cam_visualizations(mri_sag, mri_cor, bone_data,
                                 cam_sag, cam_cor, cam_pointnet,
                                 true_label, pred_label, sample_name, save_dir, idx):
    """保存Grad-CAM可视化结果"""
    # 在_save_grad_cam_visualizations中使用
    cam_sag_2d = _prepare_cam_for_display(cam_sag, expected_shape=(112, 112))
    cam_cor_2d = _prepare_cam_for_display(cam_cor, expected_shape=(112, 112))

    # 对于点云CAM，由于形状特殊(256,)，可能需要特殊处理或跳过
    if cam_pointnet is not None and hasattr(cam_pointnet, 'shape'):
        if len(cam_pointnet.shape) == 1 and cam_pointnet.shape[0] == 256:
            # 点云CAM是1D的，可以显示为条形图或跳过
            io.cprint(f"PointNet CAM is 1D with shape {cam_pointnet.shape}, skipping display")
            cam_pointnet_2d = None
        else:
            cam_pointnet_2d = _prepare_cam_for_display(cam_pointnet, expected_shape=(32, 32))
    else:
        cam_pointnet_2d = None  

    
    # 创建子图
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    # MRI Sagittal原始图像
    try:
        mri_sag_slice = mri_sag[0, mri_sag.shape[1]//2].cpu().numpy()
        axes[0, 0].imshow(mri_sag_slice, cmap='gray')
        axes[0, 0].set_title('MRI Sagittal Original')
        axes[0, 0].axis('off')
    except Exception as e:
        axes[0, 0].text(0.5, 0.5, f'Error: {str(e)}', ha='center', va='center')
        axes[0, 0].set_title('MRI Sagittal - Error')
    
    # MRI Sagittal Grad-CAM
    try:
        if cam_sag_2d is not None:
            axes[0, 1].imshow(mri_sag_slice, cmap='gray')
            axes[0, 1].imshow(cam_sag_2d, cmap='jet', alpha=0.5)
            axes[0, 1].set_title('MRI Sagittal Grad-CAM')
        else:
            axes[0, 1].text(0.5, 0.5, 'No CAM data', ha='center', va='center')
            axes[0, 1].set_title('MRI Sagittal - No CAM')
        axes[0, 1].axis('off')
    except Exception as e:
        axes[0, 1].text(0.5, 0.5, f'Error: {str(e)}', ha='center', va='center')
        axes[0, 1].set_title('MRI Sagittal CAM - Error')
    
    # MRI Coronal原始图像
    try:
        mri_cor_slice = mri_cor[0, mri_cor.shape[1]//2].cpu().numpy()
        axes[1, 0].imshow(mri_cor_slice, cmap='gray')
        axes[1, 0].set_title('MRI Coronal Original')
        axes[1, 0].axis('off')
    except Exception as e:
        axes[1, 0].text(0.5, 0.5, f'Error: {str(e)}', ha='center', va='center')
        axes[1, 0].set_title('MRI Coronal - Error')
    
    # MRI Coronal Grad-CAM
    try:
        if cam_cor_2d is not None:
            axes[1, 1].imshow(mri_cor_slice, cmap='gray')
            axes[1, 1].imshow(cam_cor_2d, cmap='jet', alpha=0.5)
            axes[1, 1].set_title('MRI Coronal Grad-CAM')
        else:
            axes[1, 1].text(0.5, 0.5, 'No CAM data', ha='center', va='center')
            axes[1, 1].set_title('MRI Coronal - No CAM')
        axes[1, 1].axis('off')
    except Exception as e:
        axes[1, 1].text(0.5, 0.5, f'Error: {str(e)}', ha='center', va='center')
        axes[1, 1].set_title('MRI Coronal CAM - Error')
    
    # PointNet++ Grad-CAM
    try:
        if cam_pointnet_2d is not None:
            axes[0, 2].imshow(cam_pointnet_2d, cmap='jet')
            axes[0, 2].set_title('PointNet++ Grad-CAM')
        else:
            axes[0, 2].text(0.5, 0.5, 'No PointNet CAM', ha='center', va='center')
            axes[0, 2].set_title('PointNet++ - No CAM')
        axes[0, 2].axis('off')
    except Exception as e:
        axes[0, 2].text(0.5, 0.5, f'Error: {str(e)}', ha='center', va='center')
        axes[0, 2].set_title('PointNet++ CAM - Error')
    
    # 添加预测信息
    true_label_str = "T1" if true_label == 0 else "T2"
    pred_label_str = "T1" if pred_label == 0 else "T2"
    axes[1, 2].text(0.1, 0.5, 
                   f'Sample: {sample_name}\nTrue: {true_label_str}\nPred: {pred_label_str}',
                   fontsize=12, transform=axes[1, 2].transAxes)
    axes[1, 2].axis('off')
    
    plt.suptitle(f'Grad-CAM - Wrong Prediction #{idx+1}', fontsize=16)
    plt.tight_layout()
    
    # 确保目录存在
    os.makedirs(save_dir, exist_ok=True)
    plt.savefig(os.path.join(save_dir, f'grad_cam_{sample_name}.png'), 
                dpi=300, bbox_inches='tight')
    plt.close()

def debug_model_layers(model, io, device):
    """打印模型中所有可用的层名和输出形状"""
    io.cprint("\nAvailable layers in model with expected output shapes:")
    
    # 测试输入数据
    test_bone = torch.randn(4, 3, 2048).to(device)
    test_mri_sag = torch.randn(4, 16, 112, 112).to(device)
    test_mri_cor = torch.randn(4, 16, 112, 112).to(device)
    
    # 预处理
    # test_bone = test_bone.permute(0, 2, 1)
    # if 'vit' in args.exp_name:
    #     test_mri_sag = test_mri_sag.unsqueeze(1)
    #     test_mri_cor = test_mri_cor.unsqueeze(1)
    
    # 注册前向钩子来检查各层输出
    activations = {}
    def get_activation(name):
        def hook(model, input, output):
            activations[name] = output.shape
        return hook
    
    hooks = []
    for name, module in model.named_modules():
        if isinstance(module, (nn.Conv2d, nn.Conv3d, nn.BatchNorm2d, nn.BatchNorm3d, 
                             nn.MaxPool2d, nn.MaxPool3d, nn.AdaptiveAvgPool2d, nn.AdaptiveAvgPool3d)):
            hook = module.register_forward_hook(get_activation(name))
            hooks.append(hook)
    
    # 前向传播一次
    with torch.no_grad():
        model(test_bone, test_mri_sag, test_mri_cor)
    
    # 打印各层信息
    for name, shape in activations.items():
        io.cprint(f"  {name}: {shape}")
    
    # 移除钩子
    for hook in hooks:
        hook.remove()
    
    return activations

# 选择合适的目标层
def select_target_layers(layer_shapes, io):
    """选择空间分辨率较高的层作为目标层"""
    
    good_layers = []
    
    for name, shape in layer_shapes.items():
        # 对于2D/3D卷积层，选择空间维度较大的
        if len(shape) >= 4:  # 至少有batch, channel, height, width
            spatial_dims = shape[2:]  # 获取空间维度
            spatial_size = np.prod(spatial_dims)  # 计算空间尺寸
            
            # 筛选条件：空间尺寸足够大，且不是最后的全局池化层
            if spatial_size > 100 and 'pool' not in name.lower():
                good_layers.append((name, shape, spatial_size))
    
    # 按空间尺寸排序
    good_layers.sort(key=lambda x: x[2], reverse=True)
    
    io.cprint("\nRecommended target layers (sorted by spatial size):")
    for name, shape, size in good_layers[:10]:  # 显示前10个
        io.cprint(f"  {name}: {shape} (size: {size})")
    
    return good_layers

def _prepare_cam_for_display(cam, expected_shape=(112, 112)):
    """准备CAM用于显示"""
    if cam is None:
        return None
    
    # 处理不同形状的CAM
    if hasattr(cam, 'shape'):
        if len(cam.shape) == 3:  # 3D [depth, height, width]
            # 选择中间切片
            mid_slice = cam.shape[0] // 2
            cam_slice = cam[mid_slice]
            # 上采样到期望尺寸
            if cam_slice.shape != expected_shape:
                cam_slice = cv2.resize(cam_slice, expected_shape)
            return cam_slice
        
        elif len(cam.shape) == 2:  # 2D [height, width]
            # 直接上采样
            if cam.shape != expected_shape:
                cam = cv2.resize(cam, expected_shape)
            return cam
        
        elif len(cam.shape) == 1:  # 1D
            # 尝试reshape为2D
            size = int(np.sqrt(cam.shape[0]))
            if size * size == cam.shape[0]:
                return cam.reshape((size, size))
            else:
                # 无法reshape，返回None
                return None
    
    return None


if __name__ == "__main__":
    # Training settings
    parser = argparse.ArgumentParser(description='Point Cloud Recognition')
    parser.add_argument('--exp_name', type=str, default='exp', metavar='N',
                        help='Name of the experiment')
    parser.add_argument('--dataset', type=str, default='modelnet40', metavar='N',
                        choices=['modelnet40'])
    parser.add_argument('--batch_size', type=int, default=4, metavar='batch_size',
                        help='Size of batch)')
    parser.add_argument('--test_batch_size', type=int, default=4, metavar='batch_size',
                        help='Size of batch)')
    parser.add_argument('--epochs', type=int, default=250, metavar='N',
                        help='number of episode to train ')
    parser.add_argument('--use_sgd', type=bool, default=False,
                        help='Use SGD')
    parser.add_argument('--lr', type=float, default=0.0001, metavar='LR',
                        help='learning rate (default: 0.001, 0.1 if using sgd)')
    parser.add_argument('--momentum', type=float, default=0.9, metavar='M',
                        help='SGD momentum (default: 0.9)')
    parser.add_argument('--no_cuda', type=bool, default=False,
                        help='enables CUDA training')
    parser.add_argument('--seed', type=int, default=1, metavar='S',
                        help='random seed (default: 1)')
    parser.add_argument('--eval', type=bool,  default=True,
                        help='evaluate the model')
    parser.add_argument('--num_points', type=int, default=2048,
                        help='num of points to use')
    parser.add_argument('--dropout', type=float, default=0.5,
                        help='dropout rate')
    parser.add_argument('--model_path', type=str, default='', metavar='N',
                        help='Pretrained model path')
    parser.add_argument('--checkpoint_path', type=str, default='', metavar='N',
                        help='checkpoint_path')
    args = parser.parse_args()

    _init_()
    # now time
    nowtime = time.strftime("%Y-%m-%d-%H-%M-%S", time.localtime(time.time()))
    io = IOStream(args.checkpoint_path + '/' + args.exp_name + f'/run_{nowtime}.log')
    io.cprint(str(args))

    args.cuda = not args.no_cuda and torch.cuda.is_available()
    torch.manual_seed(args.seed)
    if args.cuda:
        io.cprint(
            'Using GPU : ' + str(torch.cuda.current_device()) + ' from ' + str(torch.cuda.device_count()) + ' devices')
        torch.cuda.manual_seed(args.seed)
    else:
        io.cprint('Using CPU')

    if not args.eval:
        train(args, io)
    else:
        test(args, io)
