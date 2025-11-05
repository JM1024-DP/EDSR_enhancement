import torch
import torch.nn as nn

import common
from .edsr import EDSR   # Stage1에서 쓰던 EDSR 재사용

def make_model(args, parent=False):
    return EDSRWithEnhancer(args)

class EnhanceNet(nn.Module):
    def __init__(self, args, conv=common.default_conv):
        super().__init__()

        if args.n_feats_enh is None:
            n_feats_enh = max(32, args.n_feats // 2) # Default: Half of EDSR, minimum 32
        else:
            n_feats_enh = args.n_feats_enh

        if args.n_resblocks_enh is None:
            n_resblocks_enh = max(4, args.n_resblocks // 2) # Default:  Half of EDSR Block number, minimum 4
        else:
            n_resblocks_enh = args.n_resblocks_enh

        self.n_feats_enh = n_feats_enh
        self.n_resblocks_enh = n_resblocks_enh

        n_feats = args.n_feats

        self.head = conv(3, n_feats_enh, 3)             # 입력/출력은 SR 이미지(3채널)
        n_blocks = getattr(args, 'n_resblocks', 8)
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
                    res_scale=1.0)
                )
        self.body = nn.Sequential(*body)
        self.tail = conv(n_feats_enh, 3, 3)

    def forward(self, x):
        x = self.head(x)
        x = self.body(x)
        x = self.tail(x)
        return x

class EDSRWithEnhancer(nn.Module):
    def __init__(self, args, conv=common.default_conv):
        super().__init__()

        # 1) Stage1: EDSR load
        self.edsr = EDSR(args, conv)

        # 2) Stage1: weight load (use args.pre_train)
        if args.pre_train and args.pre_train != '.':
            state = torch.load(args.pre_train)
            # checkpoint 포맷에 따라 키 맞춰야 함 (예시는 'model' 키 있다고 가정)
            if 'model' in state:
                self.edsr.load_state_dict(state['model'], strict=False)
            else:
                self.edsr.load_state_dict(state, strict=False)

        # 3) EDSR freeze
        for p in self.edsr.parameters():
            p.requires_grad = False
        self.edsr.eval()

        # 4) Stage2: Enhancement network
        self.enh = EnhanceNet(args, conv)

    def forward(self, x):
        # x: LR
        with torch.no_grad():
            sr1 = self.edsr(x)   # Stage1 SR

        res = self.enh(sr1)      # residual
        sr2 = sr1 + res          # Final SR (Edge enhancement)

        return sr2