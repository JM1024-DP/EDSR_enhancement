from . import common
import torch
import torch.nn as nn

def make_model(args, parent=False):
    return ELAN(args)

"""
ELAN-style block (YOLOv7의 Efficient Layer Aggregation을 SR에 맞게 변형)
- 입력/출력 채널은 동일(n_feats 유지)
- 1x1 conv로 두 갈래 분기
  * 한 갈래는 shallow feature(얕은 특징)
  * 다른 갈래는 3x3 conv를 여러 번 통과하며 깊은 특징 추출
- 중간 결과들을 concat 후 1x1 conv로 다시 n_feats로 합치고, residual 연결(x + F(x))
"""

class ELANBlock(nn.Module):

    def __init__(self, n_feats, conv=common.default_conv,
                 num_layers=4, res_scale=1.0):
        super(ELANBlock, self).__init__()

        self.res_scale = res_scale

        hidden = n_feats // 2  # 내부 채널 수 (임의로 절반 사용)

        # 두 개의 1x1 conv로 분기
        self.conv1 = conv(n_feats, hidden, 1)
        self.conv2 = conv(n_feats, hidden, 1)

        # 깊은 브랜치: 3x3 conv 여러 번
        deep_layers = []
        for _ in range(num_layers):
            deep_layers.append(conv(hidden, hidden, 3))
        self.deep_branch = nn.ModuleList(deep_layers)

        # concat 후 채널 수: shallow 1개 + deep 단계 수
        concat_channels = hidden * (1 + num_layers)

        # 1x1 conv로 다시 n_feats 로 줄이기
        self.fuse = conv(concat_channels, n_feats, 1)

        self.act = nn.ReLU(True)

    def forward(self, x):
        # 얕은 브랜치
        y0 = self.act(self.conv1(x))

        # 깊은 브랜치
        y = self.act(self.conv2(x))
        ys = [y0]

        for layer in self.deep_branch:
            y = self.act(layer(y))
            ys.append(y)

        # 채널 방향 concat
        y_cat = torch.cat(ys, dim=1)

        # 최종 1x1 + residual
        out = self.fuse(y_cat)
        out = out.mul(self.res_scale) + x
        return out

"""
- head: Conv(in -> n_feats)
- body: [ELANBlock × n_resblocks] + Conv(n_feats -> n_feats)
- tail: Upsampler + Conv(n_feats -> n_colors)
"""

class ELAN(nn.Module):

    def __init__(self, args, conv=common.default_conv):
        super(ELAN, self).__init__()

        n_resblocks = args.n_resblocks   # ELANBlock 개수
        n_feats = args.n_feats           # feature 채널 수
        kernel_size = 3
        scale = args.scale[0]            # 첫 스케일만 사용
        act = nn.ReLU(True)

        res_scale = getattr(args, 'res_scale', 1.0)

        # 색상 채널 수 (보통 3)
        n_colors = args.n_colors

        # 데이터 정규화용 MeanShift
        self.sub_mean = common.MeanShift(args.rgb_range)
        self.add_mean = common.MeanShift(args.rgb_range, sign=1)

        # Head: 입력 -> feature
        m_head = [
            conv(n_colors, n_feats, kernel_size)
        ]

        # Body: ELANBlock 반복 + Conv
        m_body = []
        for _ in range(n_resblocks):
            m_body.append(ELANBlock(n_feats, conv=conv,
                                    num_layers=4,
                                    res_scale=res_scale))
        # 마지막 conv (EDSR body 와 동일 개념)
        m_body.append(conv(n_feats, n_feats, kernel_size))

        # Tail: Upsampler + 최종 복원 conv
        m_tail = [
            common.Upsampler(conv, scale, n_feats, act=False),
            conv(n_feats, n_colors, kernel_size)
        ]

        self.head = nn.Sequential(*m_head)
        self.body = nn.Sequential(*m_body)
        self.tail = nn.Sequential(*m_tail)

    def forward(self, x):
        # x: [B, n_colors, H, W]  (예: 3 x 224 x 224)
        x = self.sub_mean(x)

        x = self.head(x)
        res = self.body(x)
        res += x  # global residual

        x = self.tail(res)
        x = self.add_mean(x)

        return x

    # edsr.py 와 동일한 패턴의 load_state_dict:
    #   - tail 레이어(scale 관련) 차원이 달라도 에러 없이 넘어가도록
    def load_state_dict(self, state_dict, strict=True):
        own_state = self.state_dict()
        for name, param in state_dict.items():
            if name in own_state:
                if isinstance(param, nn.Parameter):
                    param = param.data
                try:
                    own_state[name].copy_(param)
                except Exception:
                    # tail 쪽은 스케일 변경 시 mismatch 날 수 있으므로 예외 허용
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
                    raise KeyError('unexpected key "{}" in state_dict'
                                   .format(name))