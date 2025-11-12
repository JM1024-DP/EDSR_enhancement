import torch
import torch.nn as nn
import torch.nn.functional as F

"""
Edge-aware L1 loss

- sr, hr: (B, C, H, W), 컬러 이미지 포함
- hr(ground-truth)에 Sobel 필터 적용 → gradient magnitude M 계산
- 배치 단위 min-max 정규화 후 w = 1 + alpha * M_norm
- 최종 loss = mean( w * |sr - hr| )
"""

class EdgeLoss(nn.Module):

    def __init__(self, alpha: float = 2.0, eps: float = 1e-6):
        super().__init__()
        self.alpha = float(alpha)
        self.eps = float(eps)

        sobel_x = torch.tensor(
            [[-1., 0., 1.],
             [-2., 0., 2.],
             [-1., 0., 1.]],
            dtype=torch.float32
        ).view(1, 1, 3, 3)

        sobel_y = torch.tensor(
            [[-1., -2., -1.],
             [ 0.,  0.,  0.],
             [ 1.,  2.,  1.]],
            dtype=torch.float32
        ).view(1, 1, 3, 3)

        # register_buffer → .to(device), .half() 등에 자동으로 따라감
        self.register_buffer("sobel_x", sobel_x)
        self.register_buffer("sobel_y", sobel_y)

    def _edge_weight_map(self, gt: torch.Tensor) -> torch.Tensor:
        """
        gt: (B, C, H, W) ground-truth HR 이미지
        return: (B, 1, H, W) edge weight map w
        """
        if gt.dim() != 4:
            raise ValueError(
                f"[EdgeLoss] gt must be 4D (B,C,H,W), got {tuple(gt.shape)}"
            )

        B, C, H, W = gt.shape

        # Sobel 커널을 입력 텐서의 device/dtype에 맞추고 채널 수만큼 확장
        sobel_x = self.sobel_x.to(gt.device, gt.dtype).repeat(C, 1, 1, 1)  # (C,1,3,3)
        sobel_y = self.sobel_y.to(gt.device, gt.dtype).repeat(C, 1, 1, 1)

        # groups=C → 각 채널에 독립적으로 Sobel 적용
        Gx = F.conv2d(gt, sobel_x, padding=1, groups=C)
        Gy = F.conv2d(gt, sobel_y, padding=1, groups=C)

        # 채널별 gradient magnitude
        M = torch.sqrt(Gx ** 2 + Gy ** 2 + self.eps)   # (B, C, H, W)

        # 채널 평균 → 단일 에지 맵 (B,1,H,W)
        M = M.mean(dim=1, keepdim=True)

        # 배치별 min-max 정규화
        M_flat = M.view(B, -1)
        M_min = M_flat.min(dim=1)[0].view(B, 1, 1, 1)
        M_max = M_flat.max(dim=1)[0].view(B, 1, 1, 1)
        M_norm = (M - M_min) / (M_max - M_min + self.eps)

        # 최종 가중치 맵: [1, 1+alpha]
        w = 1.0 + self.alpha * M_norm
        return w

    def forward(self, sr: torch.Tensor, hr: torch.Tensor) -> torch.Tensor:
        """
        sr: (B, C, H, W) super-resolved output
        hr: (B, C, H, W) ground-truth HR

        반환: 에지 가중 L1 loss (스칼라)
        """
        if sr.shape != hr.shape:
            raise ValueError(
                f"[EdgeLoss] sr and hr must have same shape, "
                f"got {tuple(sr.shape)} vs {tuple(hr.shape)}"
            )

        w = self._edge_weight_map(hr)           # (B,1,H,W)
        diff = torch.abs(sr - hr)              # (B,C,H,W)

        edge_l1 = torch.mean(w * diff)

        return edge_l1