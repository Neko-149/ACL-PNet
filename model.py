import torch
import torch.nn as nn
import torch.nn.init as init
import torch.nn.functional as F
import math
from collections import OrderedDict
from util import sample_and_group 
from torchvision import models
from swin_trans_model import SwinTransformer3D
from pointnet2_utils import PointNetSetAbstraction
from resnet import resnet_34
from vit_pytorch.vit_3d import ViT

# 图像双路 + 点云单路
class DeTNet_SCMRI(nn.Module):
    # 结合了DenseNet和Transformer的网络, 将Dense3D 128维输出和PCT 256维输出拼接后接全连接层
    def __init__(self, options, growth_rate=4, num_init_features=96, bn_size=4, drop_rate=0, concat=True):
        super(DeTNet_SCMRI, self).__init__()
        self.densenet = Dense3D(options, growth_rate, num_init_features, bn_size, drop_rate, concat)
        self.pct = Pct(options, concat)
        self.crossattn = crossAttn(256, 256, 2)
        self.MRNet = MRNet(options, concat)
        self.pointnet2 = PointNet_2(2, concat)
        self.resnet_34 = ResNet_34(concat)
        # MRNet 256, PCT 256, Dense3D 128, swin 3D 768, pointnet2 256, resnet_34 512, vit_3d 256
        self.swinTransformer3D = SwinTransformer3D(in_chans=1,
                            patch_size=(2,2,2),
                            window_size=(1,7,7),
                            embed_dim=96,
                            depths=(2, 2, 6, 2),
                            num_heads=(3, 6, 12, 24),
                            mlp_ratio = 4.,
                            qkv_bias=True,
                            qk_scale=None,
                            drop_rate=0.,
                            attn_drop_rate=0.,
                            drop_path_rate=0.2,
                            patch_norm=True,
                            num_classes=2,
                            concat = concat)
        self.vit_3d =  ViT(
                            image_size = 112,          # image size
                            frames = 16,               # number of frames
                            image_patch_size = 16,     # image patch size
                            frame_patch_size = 2,      # frame patch size
                            num_classes = 2,
                            dim = 256,
                            depth = 6,
                            heads = 8,
                            mlp_dim = 2048,
                            dropout = 0.1,
                            emb_dropout = 0.1,
                            channels = 1,
                            concat = concat
                            )
        self.weightedSum = weightedSum(256, 256, 2)
        self.fc = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, 2)
        )
        self.projection = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU()
        )
        

    def forward(self, x1, x2, x3):
        # x1: bone_data, x2: mri_data_sag, x3 :mri_data_cor
        #x1 = self.pct(x1)
        # x2 = self.resnet_34(x2)
        x1 = self.pointnet2(x1)
        x2 = self.densenet(x2)
        x3 = self.densenet(x3)
        # x2 = self.swinTransformer3D(x2)
        # x2 = self.projection(x2)
        # x2 = self.pointnet2(x2)
        # concat
        # x = torch.cat([x1, x2, x3], dim=1)
        # x = self.fc(x)
        # 方法2: 交叉注意力
        # unsqueeze(1)是为了增加一个维度，使得x1和x2为3维张量
        # x2 = x2.unsqueeze(0)
        # x3 = x3.unsqueeze(0)
        if x1.dim() == 1:
            x1 = x1.unsqueeze(0)  # (256,) 强制变回 (1, 256)
        if x2.dim() == 1:
            x2 = x2.unsqueeze(0)  # (128,) 强制变回 (1, 128)
        if x3.dim() == 1:
            x3 = x3.unsqueeze(0)  # (128,) 强制变回 (1, 128)
        xm = torch.cat([x2, x3], dim=1)
        x1 = x1.unsqueeze(1)
        xm = xm.unsqueeze(1)
        x = self.crossattn(xm, x1)
        # 方法3: 加权相加
        # xm = torch.cat([x2, x3], dim=1)
        # x = self.weightedSum(xm, x1)

        return x


# 图像单路 + 点云单路
class DeTNet(nn.Module):
    # 结合了DenseNet和Transformer的网络, 将Dense3D 128维输出和PCT 256维输出拼接后接全连接层
    def __init__(self, options, growth_rate=4, num_init_features=96, bn_size=4, drop_rate=0, concat=True):
        super(DeTNet, self).__init__()
        # self.densenet = Dense3D(options, growth_rate, num_init_features, bn_size, drop_rate, concat)
        # self.pct = Pct(options, concat)
        # self.crossattn = crossAttn(128, 256, 2)
        # self.MRNet = MRNet(options, concat)
        # # MRNet 256, PCT 256, Dense3D 128
        # self.weightedSum = weightedSum(128, 256, 2)
        # self.fc = nn.Sequential(
        #     nn.Linear(512, 256),
        #     nn.ReLU(),
        #     nn.Dropout(0.5),
        #     nn.Linear(256, 2)
        # )
        self.densenet = Dense3D(options, growth_rate, num_init_features, bn_size, drop_rate, concat)
        self.swinTransformer3D = SwinTransformer3D(in_chans=1,
                            patch_size=(2,2,2),
                            window_size=(1,7,7),
                            embed_dim=96,
                            depths=(2, 2, 6, 2),
                            num_heads=(3, 6, 12, 24),
                            mlp_ratio = 4.,
                            qkv_bias=True,
                            qk_scale=None,
                            drop_rate=0.,
                            attn_drop_rate=0.,
                            drop_path_rate=0.2,
                            patch_norm=True,
                            num_classes=2,
                            concat = concat)
        self.vit_3d =  ViT(
                            image_size = 112,          # image size
                            frames = 16,               # number of frames
                            image_patch_size = 16,     # image patch size
                            frame_patch_size = 2,      # frame patch size
                            num_classes = 2,
                            dim = 256,
                            depth = 6,
                            heads = 8,
                            mlp_dim = 2048,
                            dropout = 0.1,
                            emb_dropout = 0.1,
                            channels = 1,
                            concat = concat
                            )
        self.pct = Pct(options, concat)
        self.crossattn = crossAttn(128, 256, 2)
        self.MRNet = MRNet(options, concat)
        self.pointnet2 = PointNet_2(2, concat)
        self.resnet_34 = ResNet_34(concat)
        # MRNet 256, PCT 256, Dense3D 128, swin 3D 768, pointnet2 256, resnet_34 512, vit_3d 256
        self.weightedSum = weightedSum(256, 256, 2)
        self.fc = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, 2)
        )
        self.projection = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU()
        )
        

    def forward(self, x1, x2):
        # x1: bone_data, x2: mri_data
        x1 = self.pointnet2(x1)
        # x2 = self.resnet_34(x2)
        x2 = self.vit_3d(x2)
        # x2 = self.swinTransformer3D(x2)
        # x2 = self.projection(x2)
        # x2 = self.pointnet2(x2)
        # 方法1: concat
        x = torch.cat([x1, x2], dim=1)
        x = self.fc(x)
        # 方法2: 交叉注意力
        # unsqueeze(1)是为了增加一个维度，使得x1和x2为3维张量
        # x1 = x1.unsqueeze(1)
        # x2 = x2.unsqueeze(1)
        # x = self.crossattn(x2, x1)
        # 方法3: 加权相加
        # x = self.weightedSum(x2, x1)
        return x

# 加权相加
class weightedSum(nn.Module):
    def __init__(self, feature_dim_a, feature_dim_b, num_classes):
        super(weightedSum, self).__init__()
        self.fc_a = nn.Linear(feature_dim_a, 256)  # 调整维度
        self.fc_b = nn.Linear(feature_dim_b, 256)  # 调整维度
        self.classifier = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes)
        )
    
    def forward(self, feature_a, feature_b):
        # 调整特征向量维度
        feature_a = self.fc_a(feature_a)
        feature_b = self.fc_b(feature_b)
        # feature_b = feature_b
        
        # 加权相加, 权值为超参数
        
        fused_feature = 0.7 * feature_a + 0.3 * feature_b  # 或者使用torch.cat((feature_a, feature_b), dim=-1)
        
        # 分类
        logits = self.classifier(fused_feature)  # 使用全局平均池化
        return logits

# 交叉注意力
class crossAttn(nn.Module):
    # fc_a: mri_feature -> 128 fc_b: bone_feature -> 256
    # Query（Q）: 使用特征向量A作为查询向量。nn.MultiheadAttention 预期的输入是三维的，分别对应于序列长度（sequence length）、批次大小（batch size）、和特征维度（embedding dimension）
    # Key（K） 和 Value（V）: 使用特征向量B作为键向量和值向量。
    # 通过这种方式，模型可以学习到A中的每个元素如何通过B中的信息进行加权，反之亦然。
    def __init__(self, feature_dim_a, feature_dim_b, num_classes):
        super(crossAttn, self).__init__()
        self.fc_a = nn.Linear(feature_dim_a, 256)  # 调整维度
        self.feature_dim_b = feature_dim_b
        # self.fc_b = nn.Linear(feature_dim_b, 256)  # 调整维度
        self.multihead_attn = nn.MultiheadAttention(embed_dim=256, num_heads=8)
        self.classifier = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes)
        )
    
    def forward(self, feature_a, feature_b):
        # 调整特征向量维度
        feature_a = self.fc_a(feature_a)
        # feature_b = self.fc_b(feature_b)
        
        # Cross attention
        attn_output, _ = self.multihead_attn(feature_a, feature_b, feature_b)
        
        # 特征融合
        fused_feature = feature_a + attn_output  # 或者使用torch.cat((feature_a, attn_output), dim=-1)
        
        # 分类
        logits = self.classifier(fused_feature.mean(dim=1))  # 使用全局平均池化
        return logits

class NLLSequenceLoss(nn.Module):
    """
    Custom loss function.
    Returns a loss that is the sum of all losses at each time step.
    """
    def __init__(self):
        super(NLLSequenceLoss, self).__init__()
        self.criterion = nn.NLLLoss(reduction='none')

    def forward(self, input, length, target):
        loss = []
        transposed = input.transpose(0, 1).contiguous()
        for i in range(transposed.size(0)):
            loss.append(self.criterion(transposed[i,], target.squeeze(0)).unsqueeze(1))
        loss = torch.cat(loss, 1)
        #print('loss:',loss)
        mask = torch.zeros(loss.size(0), loss.size(1)).float().cuda()

        for i in range(length.size(0)):
            L = min(mask.size(1), length[i])
            mask[i,L-1] = 1.0
        #print('mask:',mask)
        #print('mask * loss',mask*loss)
        loss = (loss * mask).sum() / mask.sum()
        return loss
        
        #return loss/transposed.size(0)

class _DenseLayer(nn.Sequential):
    def __init__(self, num_input_features, growth_rate, bn_size, drop_rate):
        super(_DenseLayer, self).__init__()
        self.add_module('norm1', nn.BatchNorm3d(num_input_features)),
        self.add_module('relu1', nn.ReLU(inplace=True)),
        self.add_module('conv1', nn.Conv3d(num_input_features, bn_size *
                        growth_rate, kernel_size=1, stride=1, bias=False)),
        self.add_module('norm2', nn.BatchNorm3d(bn_size * growth_rate)),
        self.add_module('relu2', nn.ReLU(inplace=True)),
        self.add_module('conv2', nn.Conv3d(bn_size * growth_rate, growth_rate,
                        kernel_size=3, stride=1, padding=1, bias=False)),
        self.drop_rate = drop_rate

    def forward(self, x):
        new_features = super(_DenseLayer, self).forward(x)
        if self.drop_rate > 0:
            new_features = F.dropout(new_features, p=self.drop_rate, training=self.training)
        return torch.cat([x, new_features], 1)


class _DenseBlock(nn.Sequential):
    def __init__(self, num_layers, num_input_features, bn_size, growth_rate, drop_rate):
        super(_DenseBlock, self).__init__()
        for i in range(num_layers):
            layer = _DenseLayer(num_input_features + i * growth_rate, growth_rate, bn_size, drop_rate)
            self.add_module('denselayer%d' % (i + 1), layer)


class _Transition(nn.Sequential):
    def __init__(self, num_input_features, num_output_features):
        super(_Transition, self).__init__()
        self.add_module('norm', nn.BatchNorm3d(num_input_features))
        self.add_module('relu', nn.ReLU(inplace=True))
        self.add_module('conv', nn.Conv3d(num_input_features, num_output_features,
                                          kernel_size=1, stride=1, bias=False))
        self.add_module('pool', nn.AvgPool3d(kernel_size=(2,2,2), stride=(2,2,2)))


class Dense3D(torch.nn.Module):
    def __init__(self, options, growth_rate=4, num_init_features=96, bn_size=4, drop_rate=0, concat=False):
        super(Dense3D, self).__init__()
        block_config = (24, 24, 24, 8)
        # block_config = (4, 8, 12, 8)

        self.features = nn.Sequential(OrderedDict([
            ('conv0', nn.Conv3d(1, num_init_features, kernel_size=(5, 7, 7), stride=(1, 2, 2), padding=(2, 3, 3), bias=False)),
            ('norm0', nn.BatchNorm3d(num_init_features)),
            ('relu0', nn.ReLU(inplace=True)),
            ('pool0', nn.MaxPool3d(kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1))),
        ]))
        num_features = num_init_features
        for i, num_layers in enumerate(block_config):

            block = _DenseBlock(num_layers=num_layers, num_input_features=num_features,
                                bn_size=bn_size, growth_rate=growth_rate, drop_rate=drop_rate)
            self.features.add_module('denseblock%d' % (i + 1), block)

            num_features = num_features + num_layers * growth_rate
            if i != len(block_config) - 1:
                trans = _Transition(num_input_features=num_features, num_output_features=num_features // 2)
                self.features.add_module('transition%d' % (i + 1), trans)
                num_features = num_features // 2

        # Final batch norm

        self.features.add_module('norm5', nn.BatchNorm3d(num_features))
        self.gru1 = nn.GRU(192*7*7,256, bidirectional=True, batch_first=True)
        self.gru2 = nn.GRU(512, 256, bidirectional=True, batch_first=True)

        # final global average pooling
        self.global_pool = nn.AvgPool3d(kernel_size=(2, 3, 3), stride=1)  

        self.fc = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(128, 2)
        )

        self.concat = concat

    def forward(self, x):
        x = x.unsqueeze(1)
        f2 = self.features(x)

        f2 = self.global_pool(f2)

        # 去除多余的维度
        f2 = f2.squeeze()

        # if concat , return
        if self.concat:
            return f2

        f2 = self.fc(f2)
        return f2


class Local_op(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(Local_op, self).__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=1, bias=False)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.bn2 = nn.BatchNorm1d(out_channels)

    def forward(self, x):
        b, n, s, d = x.size()  # torch.Size([32, 512, 32, 6]) 
        x = x.permute(0, 1, 3, 2)   
        x = x.reshape(-1, d, s) 
        batch_size, _, N = x.size()
        x = F.relu(self.bn1(self.conv1(x))) # B, D, N
        x = F.relu(self.bn2(self.conv2(x))) # B, D, N
        x = F.adaptive_max_pool1d(x, 1).view(batch_size, -1)
        x = x.reshape(b, n, -1).permute(0, 2, 1)
        return x

class Pct(nn.Module):
    def __init__(self, args, concat=False, output_channels=2 ):
        super(Pct, self).__init__()
        self.args = args
        self.concat = concat
        self.conv1 = nn.Conv1d(3, 64, kernel_size=1, bias=False)
        self.conv2 = nn.Conv1d(64, 64, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm1d(64)
        self.bn2 = nn.BatchNorm1d(64)
        self.gather_local_0 = Local_op(in_channels=128, out_channels=128)
        self.gather_local_1 = Local_op(in_channels=256, out_channels=256)

        self.pt_last = Point_Transformer_Last(args)

        self.conv_fuse = nn.Sequential(nn.Conv1d(1280, 1024, kernel_size=1, bias=False),
                                    nn.BatchNorm1d(1024),
                                    nn.LeakyReLU(negative_slope=0.2))


        self.linear1 = nn.Linear(1024, 512, bias=False)
        self.bn6 = nn.BatchNorm1d(512)
        self.dp1 = nn.Dropout(p=args.dropout)
        self.linear2 = nn.Linear(512, 256)
        self.bn7 = nn.BatchNorm1d(256)
        self.dp2 = nn.Dropout(p=args.dropout)
        self.linear3 = nn.Linear(256, output_channels)

    def forward(self, x):
        xyz = x.permute(0, 2, 1)
        batch_size, _, _ = x.size()
        # B, D, N
        x = F.relu(self.bn1(self.conv1(x)))
        # B, D, N
        x = F.relu(self.bn2(self.conv2(x)))
        x = x.permute(0, 2, 1)
        new_xyz, new_feature = sample_and_group(npoint=512, radius=0.15, nsample=32, xyz=xyz, points=x)         
        feature_0 = self.gather_local_0(new_feature)
        feature = feature_0.permute(0, 2, 1)
        new_xyz, new_feature = sample_and_group(npoint=256, radius=0.2, nsample=32, xyz=new_xyz, points=feature) 
        feature_1 = self.gather_local_1(new_feature)

        x = self.pt_last(feature_1)
        x = torch.cat([x, feature_1], dim=1)
        x = self.conv_fuse(x)
        x = F.adaptive_max_pool1d(x, 1).view(batch_size, -1)
        x = F.leaky_relu(self.bn6(self.linear1(x)), negative_slope=0.2)
        x = self.dp1(x)
        x = F.leaky_relu(self.bn7(self.linear2(x)), negative_slope=0.2)
        x = self.dp2(x)

        # if concat, return
        if self.concat:
            return x

        x = self.linear3(x)

        return x

class Point_Transformer_Last(nn.Module):
    def __init__(self, args, channels=256):
        super(Point_Transformer_Last, self).__init__()
        self.args = args
        self.conv1 = nn.Conv1d(channels, channels, kernel_size=1, bias=False)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=1, bias=False)

        self.bn1 = nn.BatchNorm1d(channels)
        self.bn2 = nn.BatchNorm1d(channels)

        self.sa1 = SA_Layer(channels)
        self.sa2 = SA_Layer(channels)
        self.sa3 = SA_Layer(channels)
        self.sa4 = SA_Layer(channels)

    def forward(self, x):
        # 
        # b, 3, npoint, nsample  
        # conv2d 3 -> 128 channels 1, 1
        # b * npoint, c, nsample 
        # permute reshape
        batch_size, _, N = x.size()

        # B, D, N
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x1 = self.sa1(x)
        x2 = self.sa2(x1)
        x3 = self.sa3(x2)
        x4 = self.sa4(x3)
        x = torch.cat((x1, x2, x3, x4), dim=1)

        return x

class SA_Layer(nn.Module):
    def __init__(self, channels):
        super(SA_Layer, self).__init__()
        self.q_conv = nn.Conv1d(channels, channels // 4, 1, bias=False)
        self.k_conv = nn.Conv1d(channels, channels // 4, 1, bias=False)
        self.q_conv.weight = self.k_conv.weight
        self.q_conv.bias = self.k_conv.bias

        self.v_conv = nn.Conv1d(channels, channels, 1)
        self.trans_conv = nn.Conv1d(channels, channels, 1)
        self.after_norm = nn.BatchNorm1d(channels)
        self.act = nn.ReLU()
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x):
        # b, n, c
        x_q = self.q_conv(x).permute(0, 2, 1)
        # b, c, n
        x_k = self.k_conv(x)
        x_v = self.v_conv(x)
        # b, n, n
        energy = torch.bmm(x_q, x_k)

        attention = self.softmax(energy)
        attention = attention / (1e-9 + attention.sum(dim=1, keepdim=True))
        # b, c, n
        x_r = torch.bmm(x_v, attention)
        x_r = self.act(self.after_norm(self.trans_conv(x - x_r)))
        x = x + x_r
        return x

# 以AlexNet为预训练模型，构建MRNet，16*112*112的输入，分成16组分别经过AlexNet，然后将16个输出经过最大池化，再经过一个全连接层输出最后的二分类
class MRNet(nn.Module):
    def __init__(self, args, concat=False):
        super().__init__()
        # 自己构建只用alexnet前面的部分的sequential
        self.sequential = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=4, stride=2, padding=2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
            nn.Conv2d(64, 192, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
            nn.Conv2d(192, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True)
        )
        self.maxpool = nn.AdaptiveMaxPool2d((1, 1))
        self.classifer = nn.Linear(256, 2)
        self.concat = concat


    def forward(self, x):
        # x shape: (batch_size, 16, 112, 112)
        # 16个二维数据划为reshape为3*224*224后分别经过AlexNet
        x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, x16 = torch.split(x, 1, dim=1)
        x1 = self.maxpool(self.sequential(x1))
        x2 = self.maxpool(self.sequential(x2))
        x3 = self.maxpool(self.sequential(x3))
        x4 = self.maxpool(self.sequential(x4))
        x5 = self.maxpool(self.sequential(x5))
        x6 = self.maxpool(self.sequential(x6))
        x7 = self.maxpool(self.sequential(x7))
        x8 = self.maxpool(self.sequential(x8))
        x9 = self.maxpool(self.sequential(x9))
        x10 = self.maxpool(self.sequential(x10))
        x11 = self.maxpool(self.sequential(x11))
        x12 = self.maxpool(self.sequential(x12))
        x13 = self.maxpool(self.sequential(x13))
        x14 = self.maxpool(self.sequential(x14))
        x15 = self.maxpool(self.sequential(x15))
        x16 = self.maxpool(self.sequential(x16))


        # 16个输出经过最大池化
        x = torch.cat((x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, x16), dim=2)
        x = self.maxpool(x)
        x = x.squeeze()

        # if concat, return
        if self.concat:
            return x
    
        # 经过全连接层输出最后的二分类
        x = self.classifer(x)
        return x


# pointnet_2
class PointNet_2(nn.Module):
    def __init__(self,num_class, concat=False, normal_channel=False):
        super(PointNet_2, self).__init__()
        in_channel = 6 if normal_channel else 3
        self.normal_channel = normal_channel
        self.concat = concat
        self.sa1 = PointNetSetAbstraction(npoint=512, radius=0.2, nsample=32, in_channel=in_channel, mlp=[64, 64, 128], group_all=False)
        self.sa2 = PointNetSetAbstraction(npoint=128, radius=0.4, nsample=64, in_channel=128 + 3, mlp=[128, 128, 256], group_all=False)
        self.sa3 = PointNetSetAbstraction(npoint=None, radius=None, nsample=None, in_channel=256 + 3, mlp=[256, 512, 1024], group_all=True)
        self.fc1 = nn.Linear(1024, 512)
        self.bn1 = nn.BatchNorm1d(512)
        self.drop1 = nn.Dropout(0.4)
        self.fc2 = nn.Linear(512, 256)
        self.bn2 = nn.BatchNorm1d(256)
        self.drop2 = nn.Dropout(0.4)
        self.fc3 = nn.Linear(256, num_class)

    def forward(self, xyz):
        B, _, _ = xyz.shape
        if self.normal_channel:
            norm = xyz[:, 3:, :]
            xyz = xyz[:, :3, :]
        else:
            norm = None
        l1_xyz, l1_points = self.sa1(xyz, norm)
        l2_xyz, l2_points = self.sa2(l1_xyz, l1_points)
        l3_xyz, l3_points = self.sa3(l2_xyz, l2_points)
        x = l3_points.view(B, 1024)
        x = self.drop1(F.relu(self.bn1(self.fc1(x))))
        x = self.drop2(F.relu(self.bn2(self.fc2(x))))

        # if concat, return
        if self.concat:
            return x

        x = self.fc3(x)


        x = F.log_softmax(x, -1)


        return x, l3_points

# resnet_34
class ResNet_34(nn.Module):
    def __init__(self, concat=True):
        super(ResNet_34, self).__init__()
        self.resnet = resnet_34(concat=concat)

    def forward(self, x):
        x = self.resnet(x)

        return x

class RobustGradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.activations = []
        self.gradients = []
        self.handlers = []
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, input, output):
            self.activations.append(output)

        # 使用 PyTorch 官方推荐的 module 级 backward hook，比张量 hook 稳健得多
        def backward_hook(module, grad_input, grad_output):
            # grad_output 是一个 tuple，第一个元素就是该层的输出梯度
            self.gradients.append(grad_output[0])

        target_module = dict(self.model.named_modules())[self.target_layer]
        
        self.handlers.append(target_module.register_forward_hook(forward_hook))
        self.handlers.append(target_module.register_full_backward_hook(backward_hook))

    def generate_cam(self, inputs, target_class):
        self.activations.clear()
        self.gradients.clear()

        # ========================================================
        # 【核心修复】：强制所有输入都需要梯度！
        # 这是防止底层网络（如 PointNet 第一层）在 DataParallel 中丢失 hook 的关键！
        safe_inputs = []
        for inp in inputs:
            if isinstance(inp, torch.Tensor):
                inp = inp.clone().detach().requires_grad_(True)
            safe_inputs.append(inp)
        # ========================================================

        self.model.zero_grad()
        logits = self.model(*safe_inputs)
        
        score = logits[0, target_class]
        score.backward()

        # Module backward hook 是从网络末端往前触发的
        # 所以记录的梯度列表顺序是反的，需要反转一下才能和 activations 一一对应
        grads = self.gradients[::-1]

        cams = []
        for i in range(len(self.activations)):
            activation = self.activations[i].detach()
            
            # 增加安全容错机制：即使某一层梯度真的丢失，也不会让整个程序崩溃
            if i >= len(grads) or grads[i] is None:
                print(f"Warning: Gradient for {self.target_layer} (pass {i}) is missing!")
                # 返回一个空白特征图作为备用，确保后续画图代码能正常运行
                cams.append(np.zeros(activation.shape[2:]))
                continue

            gradient = grads[i].detach()

            # 动态池化：自动适应 1D(点云), 2D(图像), 3D(Dense3D)
            pool_dims = tuple(range(2, len(gradient.shape)))
            weights = torch.mean(gradient, dim=pool_dims, keepdim=True)

            cam = torch.sum(weights * activation, dim=1).squeeze()
            cam = torch.relu(cam)

            # 归一化
            cam = cam - cam.min()
            cam = cam / (cam.max() + 1e-8)
            cams.append(cam.cpu().numpy())

        return cams

    def remove_hooks(self):
        for handle in self.handlers:
            handle.remove()
            
# 250908 grad-cam
class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self.hook_handles = []
        self._register_hooks()
    
    def _register_hooks(self):
        def forward_hook(module, input, output):
            self.activations = output.detach()
            return None
            
        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()
            return None
            
        # 查找目标层
        target_module = None
        for name, module in self.model.named_modules():
            if name == self.target_layer:
                target_module = module
                break
        
        if target_module is None:
            raise ValueError(f"Target layer '{self.target_layer}' not found")
        
        self.hook_handles.append(
            target_module.register_forward_hook(forward_hook)
        )
        self.hook_handles.append(
            target_module.register_full_backward_hook(backward_hook)
        )
    
    def generate_cam(self, input_data, target_class=None):
        # 前向传播
        output = self.model(*input_data)
        
        if target_class is None:
            target_class = output.argmax(dim=1).item()
        
        # 反向传播
        self.model.zero_grad()
        one_hot = torch.zeros_like(output)
        one_hot[0, target_class] = 1
        output.backward(gradient=one_hot, retain_graph=True)
        
        if self.gradients is None or self.activations is None:
            raise ValueError("Gradients or activations are None")
        
        # 计算权重
        if len(self.gradients.shape) >= 4:  # 2D/3D特征
            # 对空间维度求平均
            dims = tuple(range(2, len(self.gradients.shape)))
            weights = torch.mean(self.gradients, dim=dims, keepdim=True)
        else:  # 1D特征
            weights = torch.mean(self.gradients, dim=1, keepdim=True)
        
        # 生成CAM
        cam = torch.sum(weights * self.activations, dim=1)
        cam = F.relu(cam)
        
        # 归一化
        if cam.numel() > 1:
            cam = cam - cam.min()
            cam = cam / (cam.max() + 1e-8)
        
        return cam.squeeze().cpu().detach().numpy()
    
    def remove_hooks(self):
        for handle in self.hook_handles:
            handle.remove()


class GradCAM_bak:
    def __init__(self, model, target_layer_name):
        self.model = model
        self.target_layer_name = target_layer_name
        self.gradients = None
        self.activations = None
        
        # 获取目标层
        self.target_layer = None
        for name, module in self.model.named_modules():
            if name == target_layer_name:
                self.target_layer = module
                break
        
        if self.target_layer is None:
            raise ValueError(f"Target layer {target_layer_name} not found")
        
        # 注册钩子
        self.forward_hook = self.target_layer.register_forward_hook(self._forward_hook)
        self.backward_hook = self.target_layer.register_full_backward_hook(self._backward_hook)
    
    def _forward_hook(self, module, input, output):
        self.activations = output.detach()
    
    def _backward_hook(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()
    
    def generate_cam(self, input_data, target_class=None):
        # 使用eval模式
        self.model.eval()
        
        # 前向传播
        output = self.model(*input_data)
        
        if target_class is None:
            target_class = output.argmax(dim=1).item()
        
        # 反向传播
        self.model.zero_grad()
        loss = output[0, target_class]
        loss.backward(retain_graph=True)
        
        if self.gradients is None or self.activations is None:
            return None
        
        # 计算权重 - 对空间维度求平均
        if len(self.gradients.shape) >= 4:  # 2D/3D特征
            dims = tuple(range(2, len(self.gradients.shape)))
            weights = torch.mean(self.gradients, dim=dims, keepdim=True)
        else:  # 1D特征
            weights = torch.mean(self.gradients, dim=1, keepdim=True)
        
        # 生成CAM
        cam = torch.sum(weights * self.activations, dim=1)
        cam = torch.relu(cam)
        
        # 归一化
        cam_min = cam.min()
        cam_max = cam.max()
        if cam_max - cam_min > 1e-8:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = torch.zeros_like(cam)
        
        return cam.squeeze().cpu().numpy()
    
    def remove_hooks(self):
        self.forward_hook.remove()
        self.backward_hook.remove()
if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--dropout', type=float, default=0.5, help='dropout rate')
    args = parser.parse_args()
    a = Pct(args)
    print(a)


if (__name__ == '__main__'):
    options = {"model": {'numclasses': 32}}
    data = torch.zeros((4, 1, 16, 112, 112))
    m = Dense3D('')
    print(m)
    print(m(data).size())
    print(m(data))
