"""深度图像处理工具。单帧输入采用 (N, 1, H, W) 浮点张量，归一化前的距离单位为米。

从 z_parkour_0/src/z_parkour/tasks/parkour/utils/depth_augmentation.py 全量迁移，
保留原实现以便逐段对照。
"""

import math

import torch
import torch.nn.functional as F


def random_depth_convolution(depth: torch.Tensor, magnitude: float = 0.05) -> torch.Tensor:
    """《Now You See That》随机卷积。为每帧扰动一个 3×3 单位卷积核，以模拟局部光学畸变。"""
    batch = depth.shape[0]
    kernels = depth.new_empty(batch, 1, 3, 3).uniform_(-magnitude, magnitude)
    kernels[:, :, 1, 1] += 1
    padded = F.pad(depth.transpose(0, 1), (1, 1, 1, 1), mode="replicate")
    return F.conv2d(padded, kernels, groups=batch).transpose(0, 1)


def _depth_noise_amplitude(depth: torch.Tensor, coefficients: torch.Tensor) -> torch.Tensor:
    """《Now You See That》噪声模型。用每个环境的三个系数计算随深度变化的二次噪声幅度。"""
    if coefficients.shape != (depth.shape[0], 3):
        raise ValueError("Expected three noise coefficients per depth image.")
    c0, c1, c2 = coefficients[:, :, None, None].split(1, dim=1)
    return (c0 + depth * (c1 + depth * c2)).abs()


def gaussian_depth_noise(depth: torch.Tensor, coefficients: torch.Tensor) -> torch.Tensor:
    """《Now You See That》高斯噪声。按深度调整逐像素噪声，论文中每个环境的系数采自 [-0.03, 0.03]。"""
    return depth + _depth_noise_amplitude(depth, coefficients) * torch.randn_like(depth)


def perlin_depth_noise(
    depth: torch.Tensor, coefficients: torch.Tensor, octaves: int = 5, persistence: float = 0.5
) -> torch.Tensor:
    """《Now You See That》结构化噪声。叠加多个尺度的 Perlin 噪声，persistence 控制每一层的幅值衰减。"""
    batch, _, height, width = depth.shape
    y = (torch.arange(height, device=depth.device, dtype=depth.dtype) + 0.5) / height
    x = (torch.arange(width, device=depth.device, dtype=depth.dtype) + 0.5) / width
    noise = torch.zeros_like(depth[:, 0])
    for octave in range(octaves):
        cells = 2**octave
        angles = depth.new_empty(batch, cells + 1, cells + 1).uniform_(0, math.tau)
        grad_x, grad_y = angles.cos(), angles.sin()
        cell_x, cell_y = (x * cells).long(), (y * cells).long()
        dx, dy = x * cells - cell_x, (y * cells - cell_y)[:, None]
        # 五次插值使相邻网格之间的噪声平滑过渡。
        wx = dx**3 * (dx * (dx * 6 - 15) + 10)
        wy = dy**3 * (dy * (dy * 6 - 15) + 10)
        for row in (0, 1):
            for col in (0, 1):
                iy, ix = cell_y[:, None] + row, cell_x + col
                dot = grad_x[:, iy, ix] * (dx - col) + grad_y[:, iy, ix] * (dy - row)
                noise += dot * (wy if row else 1 - wy) * (wx if col else 1 - wx) * persistence**octave
    return depth + noise[:, None] * _depth_noise_amplitude(depth, coefficients)


def random_depth_scale(depth: torch.Tensor, low: float = 0.9, high: float = 1.1) -> torch.Tensor:
    """《Now You See That》深度标定扰动。对每张图的所有像素使用同一随机比例缩放距离。"""
    return depth * depth.new_empty(depth.shape[0], 1, 1, 1).uniform_(low, high)


def depth_pixel_failures(
    depth: torch.Tensor, max_depth: float, p_zero: float = 0.001, p_max: float = 0.001
) -> torch.Tensor:
    """《Now You See That》坏点模拟。按两个互斥的概率区间将像素置零或设为量程上限。"""
    if p_zero < 0 or p_max < 0 or p_zero + p_max > 1:
        raise ValueError("Pixel failure probabilities must be nonnegative and sum to at most one.")
    draw = torch.rand_like(depth)
    return torch.where(draw < p_zero, 0.0, torch.where(draw < p_zero + p_max, max_depth, depth))


def resize_crop_depth(
    depth: torch.Tensor, resize_hw: tuple[int, int] = (36, 64), crop_hw: tuple[int, int] = (18, 36)
) -> torch.Tensor:
    """《Hiking in the Wild》部署预处理。先缩放再中心裁剪，尺寸按（高，宽）给出。

    此处选用最近邻插值，以保留实机原始零值空洞，供后续空间填补。
    """
    height, width = resize_hw
    crop_h, crop_w = crop_hw
    if not (0 < crop_h <= height and 0 < crop_w <= width):
        raise ValueError("Crop must fit inside the resized image.")
    resized = F.interpolate(depth, size=resize_hw, mode="nearest-exact")
    top, left = (height - crop_h) // 2, (width - crop_w) // 2
    return resized[:, :, top : top + crop_h, left : left + crop_w]


def range_gaussian_noise(depth: torch.Tensor, near: float, far: float, std: float) -> torch.Tensor:
    """《Hiking in the Wild》仿真噪声。仅对有效量程内的像素叠加标准差为 std 米的高斯噪声。"""
    if not (0 <= near < far and std >= 0):
        raise ValueError("Invalid depth range or noise standard deviation.")
    return torch.where((depth >= near) & (depth <= far), depth + torch.randn_like(depth) * std, depth)


def disparity_artifacts(
    depth: torch.Tensor, patch_hw: tuple[int, int], probability: float, white_depth: float
) -> torch.Tensor:
    """《Hiking in the Wild》仿真视差伪影。此处用随机矩形模拟连续白块，每张图按概率添加一块。

    patch_hw 指定白块的高和宽，white_depth 是归一化后应呈白色的米制深度。
    """
    n, _, h, w = depth.shape
    ph, pw = patch_hw
    if not (0 < ph <= h and 0 < pw <= w and 0 <= probability <= 1):
        raise ValueError("Invalid patch size or probability.")
    shape = (n, 1, 1, 1)
    top = torch.randint(h - ph + 1, shape, device=depth.device)
    left = torch.randint(w - pw + 1, shape, device=depth.device)
    y = torch.arange(h, device=depth.device)[:, None] - top
    x = torch.arange(w, device=depth.device) - left
    enabled = torch.rand(shape, device=depth.device) < probability
    mask = enabled & (y >= 0) & (y < ph) & (x >= 0) & (x < pw)
    return torch.where(mask, white_depth, depth)


def gaussian_depth_blur(depth: torch.Tensor, kernel_size: int, sigma: float) -> torch.Tensor:
    """《Hiking in the Wild》高斯模糊。仿真中模拟运动模糊，实机中抑制高频抖动，sigma 以像素计。"""
    if kernel_size <= 0 or kernel_size % 2 == 0 or sigma <= 0:
        raise ValueError("Expected a positive odd kernel size and positive sigma.")
    radius = kernel_size // 2
    offsets = torch.arange(-radius, radius + 1, dtype=depth.dtype, device=depth.device)
    weights = torch.exp(-0.5 * (offsets / sigma).square())
    weights = weights / weights.sum()
    kernel = torch.outer(weights, weights)[None, None]
    return F.conv2d(F.pad(depth, (radius,) * 4, mode="replicate"), kernel)


def normalize_depth(depth: torch.Tensor, near: float, far: float) -> torch.Tensor:
    """《Hiking in the Wild》和《Now You See That》共用步骤。将米制深度限幅并线性映射到 [0, 1]。"""
    if not 0 <= near < far:
        raise ValueError("Expected 0 <= near < far.")
    finite = depth.nan_to_num(nan=near, posinf=far, neginf=near)
    return ((finite - near) / (far - near)).clamp(0, 1)


def depth_frame_dropout(depth: torch.Tensor, probability: float, mean: float, std: float) -> torch.Tensor:
    """《Hiking in the Wild》仿真异常观测。归一化后按帧采样，用指定分布的高斯噪声替换整帧。"""
    if not (0 <= probability <= 1 and std >= 0):
        raise ValueError("Invalid dropout probability or noise standard deviation.")
    drop = torch.rand((depth.shape[0], 1, 1, 1), device=depth.device) < probability
    return torch.where(drop, mean + std * torch.randn_like(depth), depth)


def inpaint_depth(depth: torch.Tensor, iterations: int) -> torch.Tensor:
    """《Hiking in the Wild》实机空洞填补。此处每轮用 3×3 邻域的有效深度均值向空洞内扩展一像素。

    保留已有的正有限深度。指定轮数后，仍无有效邻居的位置输出零。
    """
    if iterations < 0:
        raise ValueError("Expected a nonnegative number of iterations.")
    valid = torch.isfinite(depth) & (depth > 0)
    result = torch.where(valid, depth, 0.0)
    for _ in range(iterations):
        total = F.avg_pool2d(result, 3, stride=1, padding=1, divisor_override=1)
        count = F.avg_pool2d(valid.to(depth.dtype), 3, stride=1, padding=1, divisor_override=1)
        result = torch.where(valid, result, total / count.clamp_min(1))
        valid = count > 0
    return result


def strided_depth_history(history: torch.Tensor, stride: int, frames: int = 8, delay: int = 1) -> torch.Tensor:
    """《Hiking in the Wild》时序采样。从同一回合按旧到新排列的 (N,T,H,W) 深度缓存取帧。

    跳过最新 delay 帧，以 stride 为间隔返回 (N,frames,H,W)，输出顺序为从新到旧。
    """
    oldest = history.shape[1] - 1 - delay - (frames - 1) * stride
    if stride < 1 or frames < 1 or delay < 0 or oldest < 0:
        raise ValueError("Insufficient history or invalid frame sampling parameters.")
    return history[:, oldest : history.shape[1] - delay : stride].flip((1,))
