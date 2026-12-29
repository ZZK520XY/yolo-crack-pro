import torch
import torch.nn as nn
import torch.nn.functional as F
from ultralytics.nn.modules.conv import Conv
from ultralytics.nn.modules.block import C2f

class ARConv(nn.Module):
    """
    自适应多分支矩形卷积 (Adaptive Rectangular Conv - TensorRT 友好版)
    完全避开 DCN 的段错误，完美适配 NVIDIA Jetson 边缘计算部署。
    """
    def __init__(self, c1, c2, k=3, s=1, p=None, g=1, act=True):
        super().__init__()
        # 分支 1：基础方形分支 (捕捉常规局部特征)
        self.cv_base = Conv(c1, c2, k=3, s=s, p=1, g=g)
        
        # 分支 2：水平矩形分支 (特化捕捉“横向”细长裂纹)
        self.cv_horz = Conv(c1, c2, k=(1, 5), s=s, p=(0, 2), g=g)
        
        # 分支 3：垂直矩形分支 (特化捕捉“纵向”细长裂纹)
        self.cv_vert = Conv(c1, c2, k=(5, 1), s=s, p=(2, 0), g=g)
        
        # 自适应形态选择器 (基于特征，自动判断当前像素是横向还是纵向裂纹)
        self.shape_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c1, 3, 1, bias=False),
            nn.Softmax(dim=1)
        )

    def forward(self, x):
        # 计算形状权重 w (B, 3, 1, 1)
        w = self.shape_attention(x) 
        
        # 根据裂纹的真实走向，自适应融合不同矩形卷积的结果
        return self.cv_base(x) * w[:, 0:1, :, :] + \
               self.cv_horz(x) * w[:, 1:2, :, :] + \
               self.cv_vert(x) * w[:, 2:3, :, :]

class AR_Bottleneck(nn.Module):
    """将标准Bottleneck中的卷积替换为ARConv"""
    def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = Conv(c1, c_, k[0], 1)
        self.cv2 = ARConv(c_, c2, k[1], 1, g=g) 
        self.add = shortcut and c1 == c2

    def forward(self, x):
        return x + self.cv2(self.cv1(x)) if self.add else self.cv2(self.cv1(x))

class AR_C3k2(C2f):
    """符合 YOLO 架构规范的自适应特征提取块"""
    def __init__(self, c1, c2, n=1, c3k=False, e=0.5, g=1, shortcut=True):
        super().__init__(c1, c2, n, shortcut, g, e)
        self.m = nn.ModuleList(
            AR_Bottleneck(self.c, self.c, shortcut, g, k=(3, 3), e=1.0) for _ in range(n)
        )
class PolaAttention(nn.Module):
    """
    PolaFormer 极性感知注意力机制
    专门提取极低对比度下的路面微小裂纹信号 (CVPR 2025 设计思想)
    """
    def __init__(self, c):
        super().__init__()
        self.qkv = nn.Conv2d(c, c * 3, 1, bias=False)
        self.proj = nn.Conv2d(c, c, 1, bias=False)
        # 尖峰恢复 (Spiky Restoration) 的可学习指数
        self.power = nn.Parameter(torch.tensor(2.0)) 

    def forward(self, x):
        B, C, H, W = x.shape
        N = H * W
        qkv = self.qkv(x).reshape(B, 3, C, N)
        q, k, v = qkv.unbind(1)

        # 极性分解：分离正响应与负响应 (同号流与异号流)
        q_pos, q_neg = torch.relu(q), torch.relu(-q)
        k_pos, k_neg = torch.relu(k), torch.relu(-k)

        # 计算同号流 (正-正，负-负) 与 异号流 (正-负)
        attn_same = (q_pos.transpose(-2, -1) @ k_pos) + (q_neg.transpose(-2, -1) @ k_neg)
        attn_oppo = (q_pos.transpose(-2, -1) @ k_neg) + (q_neg.transpose(-2, -1) @ k_pos)
        
        # 融合机制与尖峰恢复 (消除高熵平滑)
        attn = (attn_same - attn_oppo) / (C ** 0.5)
        # 限制指数范围，防止训练初期梯度爆炸
        p = torch.clamp(self.power, min=1.0, max=3.0)
        attn = torch.sign(attn) * (torch.abs(attn) ** p) 
        attn = torch.softmax(attn, dim=-1)

        out = (v @ attn.transpose(-2, -1)).reshape(B, C, H, W)
        return self.proj(out)

class PolaBottleneck(nn.Module):
    """内嵌极性注意力的 Bottleneck"""
    def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = Conv(c1, c_, k[0], 1)
        self.cv2 = Conv(c_, c2, k[1], 1, g=g)
        self.attn = PolaAttention(c2)
        self.add = shortcut and c1 == c2

    def forward(self, x):
        # 卷积提取特征后，通过极性注意力进行微弱信号放大
        out = self.attn(self.cv2(self.cv1(x)))
        return x + out if self.add else out

class C3k2_Pola(C2f):
    """
    带有 PolaFormer 的 C3k2 模块
    对应报告中 Backbone P5 层的改进设计
    """
    def __init__(self, c1, c2, n=1, c3k=False, e=0.5, g=1, shortcut=True):
        super().__init__(c1, c2, n, shortcut, g, e)
        self.m = nn.ModuleList(
            PolaBottleneck(self.c, self.c, shortcut, g, k=(3, 3), e=1.0) for _ in range(n)
        )
class DSConv(nn.Module):
    """
    Dynamic Snake Convolution (类型安全版)
    """
    def __init__(self, c1, c2, k=3, s=1, p=1, g=1, act=True):
        super().__init__()
        # 🛡️ 核心修复：强制类型转换，防止 PyTorch C++ 底层报错
        g = int(g) 
        
        self.cv_base = Conv(c1, c2, k, s, p=p, g=g, act=False)
        # 为保证维度绝对安全，扩张卷积也统一使用安全组数 g
        self.cv_snake1 = Conv(c1, c2, k, s, p=2, d=2, g=g, act=False) 
        self.cv_snake2 = Conv(c1, c2, k, s, p=3, d=3, g=g, act=False)
        
        self.router = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c2, 3, 1, bias=False),
            nn.Softmax(dim=1)
        )
        self.act = nn.SiLU() if act else nn.Identity()

    def forward(self, x):
        base = self.cv_base(x)
        s1 = self.cv_snake1(x)
        s2 = self.cv_snake2(x)
        
        w = self.router(base)
        out = base * w[:, 0:1, :, :] + s1 * w[:, 1:2, :, :] + s2 * w[:, 2:3, :, :]
        return self.act(out)

class DS_Bottleneck(nn.Module):
    """内嵌蛇形卷积的 Bottleneck"""
    def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5):
        super().__init__()
        c_ = int(c2 * e)
        # 🛡️ 核心修复：强制类型转换
        g = int(g) 
        
        self.cv1 = Conv(c1, c_, k[0], 1)
        self.cv2 = DSConv(c_, c2, k[1], 1, g=g) 
        self.add = shortcut and c1 == c2

    def forward(self, x):
        return x + self.cv2(self.cv1(x)) if self.add else self.cv2(self.cv1(x))

class DS_C3k2(C2f):
    """带有 DSConv 的特征融合块"""
    def __init__(self, c1, c2, n=1, c3k=False, e=0.5, g=1, shortcut=True):
        # 🛡️ 核心修复：强制类型转换
        g = int(g) 
        super().__init__(c1, c2, n, shortcut, g, e)
        self.m = nn.ModuleList(
            DS_Bottleneck(self.c, self.c, shortcut, g, k=(3, 3), e=1.0) for _ in range(n)
        )
class OverLoCK_Upsample(nn.Module):
    """
    仿生概览上采样机制 (OverLoCK Guided Upsample)
    利用深层特征的全局上下文 (Overview) 生成动态权重 (ContMix)，
    在放大特征图之前，有效抑制阴影、接缝等复杂背景噪声。
    """
    def __init__(self, c1, c2, scale_factor=2):
        super().__init__()
        self.scale_factor = scale_factor
        
        # Overview-Net: 提取全局上下文先验 (Context Prior)
        self.overview_pool = nn.AdaptiveAvgPool2d(1)
        self.context_mlp = nn.Sequential(
            nn.Conv2d(c1, c1 // 4, 1, bias=False),
            nn.BatchNorm2d(c1 // 4),
            nn.SiLU(),
            nn.Conv2d(c1 // 4, c1, 1, bias=False),
            nn.Sigmoid()
        )

        # Focus-Net 空间聚焦: 寻找画面中类似裂纹的高频突变区域
        self.spatial_focus = nn.Sequential(
            nn.Conv2d(c1, 1, kernel_size=3, padding=1, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        # 1. 先概览 (Overview): 获取全局通道级上下文权重
        ctx_weight = self.context_mlp(self.overview_pool(x))

        # 2. 空间聚焦 (Focus): 提取局部显著性权重
        sp_weight = self.spatial_focus(x)

        # 3. 动态特征重标定 (ContMix 机制): 抑制背景噪声，放大裂纹信号
        x_focused = x * ctx_weight * sp_weight

        # 4. 执行上采样
        return F.interpolate(x_focused, scale_factor=self.scale_factor, mode='nearest')
class DN_Bottleneck(nn.Module):
    """内嵌软阈值去噪的 Bottleneck (DN-FPN 核心)"""
    def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = Conv(c1, c_, k[0], 1)
        self.cv2 = Conv(c_, c2, k[1], 1, g=g)
        # 可学习的噪声阈值门 (Noise Gate)
        self.noise_threshold = nn.Parameter(torch.zeros(1, c2, 1, 1))
        self.add = shortcut and c1 == c2

    def forward(self, x):
        out = self.cv2(self.cv1(x))
        # 软阈值化 (Soft Thresholding): 剥离微小的沥青纹理噪声激活值
        tau = torch.sigmoid(self.noise_threshold)
        out = torch.sign(out) * F.relu(torch.abs(out) - tau)
        return x + out if self.add else out

class DN_C3k2(C2f):
    """
    带有去噪功能的特征融合块 (DN-FPN Block)
    在多尺度特征拼接后，滤除底层沥青纹理带来的高频噪声。
    """
    def __init__(self, c1, c2, n=1, c3k=False, e=0.5, g=1, shortcut=True):
        super().__init__(c1, c2, n, shortcut, g, e)
        self.m = nn.ModuleList(
            DN_Bottleneck(self.c, self.c, shortcut, g, k=(3, 3), e=1.0) for _ in range(n)
        )