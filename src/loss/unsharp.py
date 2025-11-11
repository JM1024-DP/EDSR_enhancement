

import torch
import torch.nn as nn
import torch.nn.functional as F

"""
2D Gaussian kernel 생성.
- size: 홀수 권장
- sigma: 표준편차
"""
def make_gaussian_kernel(size: int = 7, sigma: float = 1.0, device=None, dtype=None):

    if size % 2 == 0:
        raise ValueError(f"Gaussian kernel size must be odd, got {size}")

    device = device if device is not None else torch.device("cpu")
    dtype = dtype if dtype is not None else torch.float32

    # 좌표계 생성
    coords = torch.arange(size, device=device, dtype=dtype) - size // 2
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")

    g = torch.exp(-(xx**2 + yy**2) / (2 * sigma**2))
    g = g / g.sum()  # 정규화

    # conv2d용 shape: [1, 1, k, k]
    g = g.view(1, 1, size, size)
    return g
"""
Unsharp Mask 기반 high-frequency loss

high_freq(x) = x - G_sigma * x
L_unsharp = L1( high_freq(sr), high_freq(hr) )
- size, sigma: Gaussian blur 파라미터
- reduction: 'mean' / 'sum' / 'none' (torch.nn.functional.l1_loss 와 동일)
"""
class UNSHARP(nn.Module):

    def __init__(
        self,
        size: int = 7,
        sigma: float = 1.0,
        reduction: str = "mean",
    ):
        super().__init__()

        self.size = int(size)
        self.sigma = float(sigma)
        self.reduction = reduction

        # 커널은 버퍼로 등록 -> .to(device) / DataParallel 시 자동 이동
        kernel = make_gaussian_kernel(self.size, self.sigma)
        self.register_buffer("gauss_kernel", kernel)  # [1,1,k,k]

    def _ensure_kernel(self, x: torch.Tensor):
        """입력 텐서의 device/dtype 에 맞게 커널 준비"""
        if self.gauss_kernel.device != x.device or self.gauss_kernel.dtype != x.dtype:
            self.gauss_kernel = make_gaussian_kernel(
                self.size, self.sigma, device=x.device, dtype=x.dtype
            )

    def _gauss_filter(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, C, H, W]
        채널별 동일 Gaussian blur (depthwise conv)
        """
        B, C, H, W = x.shape
        self._ensure_kernel(x)

        # [C,1,k,k] 로 복제 후 groups=C 로 conv
        k = self.gauss_kernel.repeat(C, 1, 1, 1)
        y = F.conv2d(x, k, padding=self.size // 2, groups=C)
        return y

    def _high_freq(self, x: torch.Tensor) -> torch.Tensor:
        """
        Unsharp mask 의 high-frequency term:
        high_freq(x) = x - blur(x)
        """
        blur = self._gauss_filter(x)
        return x - blur

    def forward(self, sr: torch.Tensor, hr: torch.Tensor) -> torch.Tensor:
        # safety: shape 일치
        if sr.shape != hr.shape:
            raise ValueError(
                f"[UNSHARP] sr and hr must have same shape, got {sr.shape} vs {hr.shape}"
            )

        sr_hf = self._high_freq(sr)
        hr_hf = self._high_freq(hr)

        # L1 기반 high-frequency loss
        loss = F.l1_loss(sr_hf, hr_hf, reduction=self.reduction)
        return loss