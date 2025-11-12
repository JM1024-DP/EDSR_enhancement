import torch
import torch.nn as nn
import torch.nn.functional as F


def make_log_kernel(size: int = 7, sigma: float = 1.5, device=None, dtype=None):
    """
    Discrete Laplacian-of-Gaussian (LoG) kernel.
    - zero-mean (sum≈0) 특성 유지
    - size: 홀수 권장(패딩 쉽게)
    """
    if size % 2 == 0:
        raise ValueError(f"LoG kernel size must be odd, got {size}")

    device = device if device is not None else torch.device("cpu")
    dtype = dtype if dtype is not None else torch.float32

    ax = torch.arange(size, device=device, dtype=dtype) - size // 2
    yy, xx = torch.meshgrid(ax, ax, indexing="ij")
    r2 = xx ** 2 + yy ** 2

    # LoG 연속식: (r^2 - 2σ^2) / (σ^4) * exp(-r^2 / (2σ^2))
    sigma2 = sigma * sigma
    norm = torch.exp(-r2 / (2.0 * sigma2))
    log = ((r2 - 2.0 * sigma2) / (sigma2 * sigma2)) * norm

    # 평균 0에 가깝게 보정(수치 오차 보정)
    log = log - log.mean()

    # conv2d용 모양 [out_ch=1, in_ch=1, kH, kW]
    log = log.view(1, 1, size, size)
    return log

"""
HFEN(High-Frequency Error Norm) Loss:
LoG(σ)로 밴드패스 필터링한 결과의 차이를 MSE로 최소화.
L_HFEN = MSE( LoG(pred), LoG(gt) )
"""

class HFEN(nn.Module):

    def __init__(
        self,
        size: int = 7,
        sigma: float = 1.5,
        reduction: str = "mean",
    ):
        super().__init__()

        self.size = int(size)
        self.sigma = float(sigma)
        self.reduction = reduction

        # 커널은 버퍼로 등록 -> .to(device)/DataParallel 시 자동 이동
        kernel = make_log_kernel(self.size, self.sigma)
        self.register_buffer("log_kernel", kernel)  # [1,1,k,k]

    def _ensure_kernel(self, x: torch.Tensor):      # 입력 텐서 dtype/device 에 맞게 커널을 준비
        if self.log_kernel.device != x.device or self.log_kernel.dtype != x.dtype:
            self.log_kernel = make_log_kernel(
                self.size, self.sigma, device=x.device, dtype=x.dtype
            )

    def _log_filter(self, x: torch.Tensor) -> torch.Tensor:     # x: [B, C, H, W] Group convolution으로 channel 별 LoG 적용

        B, C, H, W = x.shape
        self._ensure_kernel(x)

        # [C,1,k,k] 로 복제 후 groups=C 로 conv
        k = self.log_kernel.repeat(C, 1, 1, 1)
        y = F.conv2d(x, k, padding=self.size // 2, groups=C)
        return y

    def forward(self, sr: torch.Tensor, hr: torch.Tensor) -> torch.Tensor:
        # safety: shape 일치
        if sr.shape != hr.shape:
            raise ValueError(f"[HFEN] sr and hr must have same shape, got {sr.shape} vs {hr.shape}")

        # LoG 필터링
        sr_f = self._log_filter(sr)
        hr_f = self._log_filter(hr)

        # 기본은 MSE (문헌의 HFEN 정의와 합치)
        loss = F.mse_loss(sr_f, hr_f, reduction=self.reduction)
        return loss