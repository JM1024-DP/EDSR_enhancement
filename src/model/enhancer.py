import torch
import torch.nn as nn

from . import common
from .edsr import EDSR      # Stage1에서 쓰던 EDSR 재사용
from .rcan import RCAN      # Stage1에서 쓰던 RCAN 재사용
from .elan import ELAN      # Stage1에서 쓰던 ELAN 재사용

"""
args.sr_model 값에 따라 EDSR / RCAN / ELAN 백본을 생성.
- 기본값: EDSR
"""

def get_sr_backbone(args, conv=common.default_conv):

    sr_name = getattr(args, 'sr_model', 'EDSR').upper()
    if sr_name == 'EDSR':
        return EDSR(args, conv)
    elif sr_name == 'RCAN':
        return RCAN(args, conv)
    elif sr_name == 'ELAN':
        return ELAN(args, conv)
    else:
        raise ValueError(f'Unknown sr_model: {sr_name}')

def make_model(args, parent=False):
    return _WithEnhancer(args)

class EnhanceNet(nn.Module):
    def __init__(self, args, conv=common.default_conv):
        super().__init__()

        n_feats_enh_arg = getattr(args, 'n_feats_enh', None)
        if n_feats_enh_arg is None:
            n_feats_enh = max(32, args.n_feats // 2)        # Default: Half of SR model, minimum 32
        else:
            n_feats_enh = n_feats_enh_arg

        n_resblocks_enh_arg = getattr(args, 'n_resblocks_enh', None)
        if n_resblocks_enh_arg is None:
            n_resblocks_enh = max(4, args.n_resblocks // 2)     # Default: Half of SR model, minimum 4
        else:
            n_resblocks_enh = n_resblocks_enh_arg

        self.n_feats_enh = n_feats_enh
        self.n_resblocks_enh = n_resblocks_enh

        self.head = conv(3, n_feats_enh, 3)     # 입력/출력은 SR 이미지(3채널)
        n_blocks = self.n_resblocks_enh
        body = []
        for _ in range(n_blocks):
            body.append(
                common.ResidualBlock(
                    conv=conv,
                    n_feats=n_feats_enh,
                    kernel_size=3,
                    bias=True,
                    bn=False,
                    act=nn.ReLU(True),
                    res_scale=args.res_scale)
                )
        self.body = nn.Sequential(*body)
        self.tail = conv(n_feats_enh, 3, 3)

    def forward(self, x):
        x = self.head(x)
        x = self.body(x)
        x = self.tail(x)
        return x

class _WithEnhancer(nn.Module):
    def __init__(self, args, conv=common.default_conv):
        super().__init__()

        # 1) Stage1: SR Backbone (EDSR / RCAN / ELAN 중 택1)
        self.sr = get_sr_backbone(args, conv)

        # 2) Stage1: weight load  → "훈련할 때(Stage2 학습)"에만 사용
        if not getattr(args, 'test_only', False):
            if getattr(args, 'pre_train', '.') not in [None, '.']:
                state = torch.load(args.pre_train)
                if 'model' in state:
                    self.sr.load_state_dict(state['model'], strict=False)
                else:
                    self.sr.load_state_dict(state, strict=False)

        # 3) Stage1 freeze
        for p in self.sr.parameters():
            p.requires_grad = False
        self.sr.eval()

        # 4) Stage2: Enhancement network
        self.enh = EnhanceNet(args, conv)

    def forward(self, x):
        # x: LR
        with torch.no_grad():
            sr1 = self.sr(x)  # Stage1 SR

        res = self.enh(sr1)  # residual
        sr2 = sr1 + res  # Final SR (Edge enhancement)

        return sr2