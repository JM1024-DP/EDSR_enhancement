from . import common
import torch.nn as nn

def make_model(args, parent=False):
    return RCAN(args)

"""
Channel Attention Layer
- Global Average Pooling으로 채널별 통계를 뽑고
- 1x1 Conv 두 번으로 채널 간 관계를 학습한 뒤
- Sigmoid로 스케일링 계수를 만들어 입력 feature에 곱함
"""
class CALayer(nn.Module):

    def __init__(self, channel, reduction=16):
        super(CALayer, self).__init__()

        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv_du = nn.Sequential(
            nn.Conv2d(channel, channel // reduction, 1, padding=0, bias=True),
            nn.ReLU(True),
            nn.Conv2d(channel // reduction, channel, 1, padding=0, bias=True),
            nn.Sigmoid()
        )

    def forward(self, x):
        # x: [B, C, H, W]
        y = self.avg_pool(x)      # [B, C, 1, 1]
        y = self.conv_du(y)       # [B, C, 1, 1]
        return x * y              # channel scaling

"""
Residual Channel Attention Block
- Conv → ReLU → Conv → Channel Attention → Residual add
"""
class RCAB(nn.Module):

    def __init__(
        self, conv, n_feat, kernel_size, reduction,
        bias=True, bn=False, act=nn.ReLU(True), res_scale=1.0
    ):
        super(RCAB, self).__init__()

        body = []
        for i in range(2):
            body.append(conv(n_feat, n_feat, kernel_size, bias=bias))
            if bn:
                body.append(nn.BatchNorm2d(n_feat))
            if i == 0:
                body.append(act)

        self.body = nn.Sequential(*body)
        self.ca = CALayer(n_feat, reduction)
        self.res_scale = res_scale

    def forward(self, x):
        res = self.body(x)
        res = self.ca(res)
        res = res * self.res_scale
        res += x
        return res

"""
Residual Group
- [RCAB × n_resblocks] + Conv
- 그룹 단위로 한 번 더 skip connection
"""
class ResidualGroup(nn.Module):

    def __init__(
        self, conv, n_feat, kernel_size, reduction,
        n_resblocks, act, res_scale=1.0
    ):
        super(ResidualGroup, self).__init__()
        modules_body = []
        for _ in range(n_resblocks):
            modules_body.append(
                RCAB(
                    conv, n_feat, kernel_size, reduction,
                    bias=True, bn=False, act=act, res_scale=res_scale
                )
            )

        modules_body.append(conv(n_feat, n_feat, kernel_size))      # group 마지막 conv
        self.body = nn.Sequential(*modules_body)

    def forward(self, x):
        res = self.body(x)
        res += x
        return res

"""
Residual Channel Attention Network
- head: Conv (입력 RGB → feature)
- body: [ResidualGroup × n_resgroups] + Conv
- tail: Upsampler + Conv (feature → RGB)
- 전체적으로 global residual (입력 feature + body 출력)
"""
class RCAN(nn.Module):

    def __init__(self, args, conv=common.default_conv):
        super(RCAN, self).__init__()

        n_resgroups = args.n_resgroups   # Residual Group 개수
        n_resblocks = args.n_resblocks   # 각 Group 안 RCAB 개수
        n_feats = args.n_feats           # feature 채널 수
        kernel_size = 3
        reduction = args.reduction       # channel reduction ratio (보통 16)
        scale = args.scale[0]            # 첫 번째 스케일만 사용
        act = nn.ReLU(True)
        n_colors = args.n_colors

        # 정규화용 MeanShift (EDSR와 동일)
        self.sub_mean = common.MeanShift(args.rgb_range)

        # Head: 입력 RGB → feature
        m_head = [conv(n_colors, n_feats, kernel_size)]

        # Body: Residual Group 스택 + 마지막 conv
        m_body = []
        for _ in range(n_resgroups):
            m_body.append(
                ResidualGroup(
                    conv,
                    n_feat=n_feats,
                    kernel_size=kernel_size,
                    reduction=reduction,
                    n_resblocks=n_resblocks,
                    act=act,
                    res_scale=args.res_scale
                )
            )
        # body 맨 끝 conv
        m_body.append(conv(n_feats, n_feats, kernel_size))

        # Tail: Upsample + 복원 conv
        m_tail = [
            common.Upsampler(conv, scale, n_feats, act=False),
            conv(n_feats, n_colors, kernel_size)
        ]

        self.add_mean = common.MeanShift(args.rgb_range, sign=1)

        self.head = nn.Sequential(*m_head)
        self.body = nn.Sequential(*m_body)
        self.tail = nn.Sequential(*m_tail)

    def forward(self, x):
        # x: [B, 3, H, W]  (예: 3 x 224 x 224)
        x = self.sub_mean(x)
        x = self.head(x)

        res = self.body(x)
        res += x  # global residual

        x = self.tail(res)
        x = self.add_mean(x)

        return x

    # edsr.py 와 같은 방식으로 state_dict 로드 (tail mismatch 시만 무시)
    def load_state_dict(self, state_dict, strict=True):
        own_state = self.state_dict()
        for name, param in state_dict.items():
            if name in own_state:
                if isinstance(param, nn.Parameter):
                    param = param.data
                try:
                    own_state[name].copy_(param)
                except Exception:
                    if name.find('tail') == -1:
                        raise RuntimeError(
                            'While copying the parameter named {}, '
                            'whose dimensions in the model are {} and '
                            'whose dimensions in the checkpoint are {}.'
                            .format(
                                name, own_state[name].size(), param.size()
                            )
                        )
            elif strict:
                if name.find('tail') == -1:
                    raise KeyError(
                        'unexpected key "{}" in state_dict'.format(name)
                    )
        if strict:
            missing = set(own_state.keys()) - set(state_dict.keys())
            if len(missing) > 0:
                raise KeyError('missing keys in state_dict: "{}"'.format(missing))
