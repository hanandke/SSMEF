import math
import torch
import torch.nn.functional as F
import torch.utils.model_zoo as model_zoo
from torch import nn
from torch.nn import Parameter
import pdb
import numpy as np
import torch.nn.init as init

def initialize_weights(net_l, scale=1):
    if not isinstance(net_l, list):
        net_l = [net_l]
    for net in net_l:
        for m in net.modules():
            if isinstance(m, nn.Conv2d):
                init.kaiming_normal_(m.weight, a=0, mode='fan_in')
                m.weight.data *= scale  # for residual block
                if m.bias is not None:
                    m.bias.data.zero_()
            elif isinstance(m, nn.Linear):
                init.kaiming_normal_(m.weight, a=0, mode='fan_in')
                m.weight.data *= scale
                if m.bias is not None:
                    m.bias.data.zero_()
            elif isinstance(m, nn.BatchNorm2d):
                init.constant_(m.weight, 1)
                init.constant_(m.bias.data, 0.0)


def initialize_weights_xavier(net_l, scale=1):
    if not isinstance(net_l, list):
        net_l = [net_l]
    for net in net_l:
        for m in net.modules():
            if isinstance(m, nn.Conv2d):
                init.xavier_normal_(m.weight)
                m.weight.data *= scale  # for residual block
                if m.bias is not None:
                    m.bias.data.zero_()
            elif isinstance(m, nn.Linear):
                init.xavier_normal_(m.weight)
                m.weight.data *= scale
                if m.bias is not None:
                    m.bias.data.zero_()
            elif isinstance(m, nn.BatchNorm2d):
                init.constant_(m.weight, 1)
                init.constant_(m.bias.data, 0.0)

#=============================================ResBlock=========================================
class ResBlock_IN(nn.Module):
    def __init__(self,in_size,out_size):
        super(ResBlock_IN,self).__init__()
        self.identity = nn.Conv2d(in_size, out_size, 1, 1, 0)
        self.norm = nn.InstanceNorm2d(out_size//2, affine=True)

        self.conv_1 = nn.Conv2d(in_size, out_size, kernel_size=3, stride = 1, padding=1, bias=True)
        self.relu_1 = nn.Sequential( nn.LeakyReLU(0.2, inplace=False), )
        self.conv_2 = nn.Sequential( nn.Conv2d(out_size, out_size, kernel_size=3, stride = 1, padding=1, bias=True), nn.LeakyReLU(0.2, inplace=False),)

    def forward(self, x):
        out = self.conv_1(x)
        out_1, out_2 = torch.chunk(out, 2, dim=1)
        out = torch.cat([self.norm(out_1), out_2], dim=1)
        out = self.relu_1(out)
        out = self.conv_2(out)
        out += self.identity(x)
        return out 
    

#=============================================TransformerBlock=========================================
class SimplePriorTransformer(nn.Module):
    def __init__(self, dim, window_size=16, use_learned_prior=True, 
                 prior_noise_reduction=True, prior_sparsity=0.1):
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.use_learned_prior = use_learned_prior
        self.prior_noise_reduction = prior_noise_reduction
        self.prior_sparsity = prior_sparsity  # 稀疏性约束强度
        
        # 查询投影（来自源特征x）
        self.q_proj = nn.Conv2d(dim, dim, 1)
        
        # 键值投影（来自先验）- 关键修改！
        self.k_proj_prior = nn.Conv2d(dim, dim, 1)
        self.v_proj_prior = nn.Conv2d(dim, dim, 1)
        
        # 输出投影
        self.out_proj = nn.Conv2d(dim, dim, 1)
        
        # 先验编码器：将1维先验图编码为dim维特征
        # 使用LeakyReLU避免信息丢失，最后一层不加激活保留完整信息
        self.prior_encoder = nn.Sequential(
            nn.Conv2d(1, dim // 2, 3, 1, 1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(dim // 2, dim, 3, 1, 1)
            # 最后一层不加ReLU，保留负值信息
        )
        
        if use_learned_prior:
            # 自学习先验：带噪声抑制的设计
            self.prior_generator = nn.Sequential(
                nn.Conv2d(dim, dim // 2, 3, 1, 1),
                nn.BatchNorm2d(dim // 2),
                nn.ReLU(inplace=True),
                nn.Dropout2d(0.1),
                nn.Conv2d(dim // 2, dim // 4, 3, 1, 1),
                nn.BatchNorm2d(dim // 4),
                nn.ReLU(inplace=True),
                nn.Conv2d(dim // 4, 1, 3, 1, 1),
                nn.Sigmoid()
            )
            
            self.temperature = nn.Parameter(torch.ones(1) * 0.5)
            
            self.edge_branch = nn.Sequential(
                nn.Conv2d(dim, 1, 3, 1, 1),
                nn.Sigmoid()
            )
        else:
            # 传统边缘先验
            self.edge_branch = nn.Sequential(
                nn.Conv2d(dim, 1, 3, 1, 1),
                nn.Sigmoid()
            )
            self.temperature = nn.Parameter(torch.ones(1) * 0.5)

    def forward(self, x, prior=None):
        """
        交叉注意力：x作为Query，先验生成Key和Value
        Args:
            x: 源特征 [B, C, H, W]
            prior: 外部先验（传统模式使用）
        """
        B, C, H, W = x.shape
        ws = self.window_size
        assert H % ws == 0 and W % ws == 0, "H and W must be divisible by window_size"
        
        # ========== 步骤1: 生成/处理先验图 ==========
        if self.use_learned_prior:
            # 自学习先验：从特征生成
            prior_map = self.prior_generator(x)  # [B, 1, H, W]
            
            # 去噪处理
            temperature = torch.clamp(self.temperature, 0.1, 2.0)
            prior_map = torch.sigmoid((prior_map - 0.5) / temperature + 0.5)
            edge_map = self.edge_branch(x)
            prior_map = prior_map * 0.7 + edge_map * 0.3
            prior_map = torch.clamp(prior_map, 0.01, 0.99)
            
            if self.prior_noise_reduction and self.training:
                prior_map = self._gaussian_smooth(prior_map, kernel_size=3, sigma=0.8)
            
            if self.prior_sparsity > 0:
                threshold = self.prior_sparsity
                prior_map = torch.where(prior_map < threshold, 
                                       prior_map * 0.1, prior_map)
        else:
            # 传统边缘先验：外部输入
            if prior is not None:
                if prior.dim() == 2:
                    prior = prior.unsqueeze(0).unsqueeze(0)
                elif prior.dim() == 3:
                    prior = prior.unsqueeze(1)
                if prior.shape[0] != x.shape[0]:
                    prior = prior.expand(x.shape[0], -1, -1, -1)
                prior_map = F.interpolate(prior, size=(H, W), mode='bilinear', align_corners=False)
                
                # 去噪处理
                temperature = torch.clamp(self.temperature, 0.1, 2.0)
                prior_map = torch.sigmoid((prior_map - 0.5) / temperature + 0.5)
                edge_map = self.edge_branch(x)
                prior_map = prior_map * 0.7 + edge_map * 0.3
                prior_map = torch.clamp(prior_map, 0.01, 0.99)
                
                if self.prior_noise_reduction and self.training:
                    prior_map = self._gaussian_smooth(prior_map, kernel_size=3, sigma=0.8)
                
                if self.prior_sparsity > 0:
                    threshold = self.prior_sparsity
                    prior_map = torch.where(prior_map < threshold,
                                           prior_map * 0.1, prior_map)
            else:
                # 无先验时退化为自注意力
                prior_map = torch.ones(B, 1, H, W, device=x.device)
        
        # ========== 步骤2: 编码先验为特征 ==========
        prior_feat = self.prior_encoder(prior_map)  # [B, C, H, W]
        
        # ========== 步骤3: 划分窗口 ==========
        # 源特征窗口
        x_windows = x.unfold(2, ws, ws).unfold(3, ws, ws)
        x_windows = x_windows.contiguous().view(B, C, -1, ws, ws)
        num_windows = x_windows.shape[2]
        
        # 先验特征窗口
        prior_windows = prior_feat.unfold(2, ws, ws).unfold(3, ws, ws)
        prior_windows = prior_windows.contiguous().view(B, C, -1, ws, ws)
        
        # ========== 步骤4: 交叉注意力 ==========
        # Q来自源特征x，K,V来自先验
        out_windows = []
        for i in range(num_windows):
            x_win = x_windows[:,:,i,:,:]       # 源特征窗口
            p_win = prior_windows[:,:,i,:,:]   # 先验特征窗口
            
            # Query: 来自源特征
            Q = self.q_proj(x_win).flatten(2).transpose(1, 2)  # [B, ws*ws, C]
            
            # Key, Value: 来自先验
            K = self.k_proj_prior(p_win).flatten(2).transpose(1, 2)  # [B, ws*ws, C]
            V = self.v_proj_prior(p_win).flatten(2).transpose(1, 2)  # [B, ws*ws, C]
            
            # 交叉注意力: Q(x) 与 K(prior) 计算相似度，加权 V(prior)
            attn = torch.softmax(Q @ K.transpose(-2, -1) / (C ** 0.5), dim=-1)
            out = attn @ V  # [B, ws*ws, C]
            
            out = out.transpose(1, 2).reshape(B, C, ws, ws)
            out = self.out_proj(out)
            out_windows.append(out)
        
        # 重组窗口
        out = torch.cat(out_windows, dim=2)
        nH = H // ws
        nW = W // ws
        out = out.view(B, C, nH, nW, ws, ws).permute(0,1,2,4,3,5).contiguous()
        out = out.view(B, C, H, W)
        
        # 残差连接
        return x + out
    
    def _gaussian_smooth(self, x, kernel_size=3, sigma=1.0):
        """可微分的高斯平滑"""
        # 创建高斯核
        # 生成坐标网格 [-1, 0, 1] for kernel_size=3
        coords = torch.arange(-(kernel_size // 2), kernel_size // 2 + 1, device=x.device, dtype=torch.float32)
        
        # 创建2D高斯核
        y = coords.view(-1, 1).repeat(1, kernel_size)  # [kernel_size, kernel_size]
        x_coord = coords.view(1, -1).repeat(kernel_size, 1)  # [kernel_size, kernel_size]
        
        gaussian_kernel = torch.exp(-(x_coord ** 2 + y ** 2) / (2. * sigma ** 2))
        gaussian_kernel = gaussian_kernel / gaussian_kernel.sum()
        gaussian_kernel = gaussian_kernel.view(1, 1, kernel_size, kernel_size)
        
        # 应用高斯滤波
        padding = kernel_size // 2
        x_smooth = F.conv2d(x, gaussian_kernel, padding=padding, groups=1)
        return x_smooth