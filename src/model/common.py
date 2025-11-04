import math

import torch
import torch.nn as nn
import torch.nn.functional as F

''' 
role: 2D convolution을  'padding=kernel//2' 로 고정하여, 출력의 H,W를 입력과 동일하게 유지하는 helper function
- stride=1, dilation=1 가정
- kernel_size가 홀수일 때, center padding = 해상도 보존
- 인자로 conv 를 넣으면, default_conv 가 사용
'''
def default_conv(in_channels, out_channels, kernel_size, bias=True):
    return nn.Conv2d(
        in_channels, out_channels, kernel_size,
        padding=(kernel_size//2), bias=bias)

'''
role: input/output에서 channel별 평균 값을 차감하거나 가산하는 1x1 convolution
    before input: sign=-1 평균 제거(정규화)
    after output: sign=+1 평균 복원(역 정규화)
- parameter는 학습되지 않도록 고정(requires_grad=False)
- rgb_range: 입력 픽셀 값의 scale(보통 1 or 255)
- rgb_std: 채널별 표준편차. 대부분 (1,1,1)로 두어 단순하게 mean shift 수행 
'''
class MeanShift(nn.Conv2d):
    def __init__(
            self, rgb_range, rgb_mean=(0.4488, 0.4371, 0.4040), rgb_std=(1.0, 1.0, 1.0), sign=-1):

        super(MeanShift, self).__init__(3, 3, kernel_size=1) # kernel_size=1로 각 픽셀에 대한 채널 간 선형 변환만 수행. Conv2d 이지만 공간적 변화 없음
        std = torch.Tensor(rgb_std) # 표준 편차 tensor 생성 [3]
        '''
        weight setting
        - torch.eye(3): 3x3 단위 행렬 > RGB 각 채널 독립적으로 변환
        - .view(3,3,1,1): Conv2d용 shape으로 변환
        - / std.view(3,1,1,1): 채널 별 표준편차로 나누기
        - weight = diag(1/std.red, 1/std.green, 1/std.blue)
        '''
        self.weight.data = torch.eye(3).view(3, 3, 1, 1) / std.view(3, 1, 1, 1)

        '''
        bias setting
        - channel별 bias = sign * rgb_range * rgb_mean / std
        '''
        self.bias.data = sign * rgb_range * torch.Tensor(rgb_mean) / std

        '''
        parameter fixed
        - normalization layer fixed
        '''
        for p in self.parameters():
            p.requires_grad = False

'''
role: Conv → (BN) → (Act) 순서의 single stage
- feature channel 변경이나, shallow block 구성에 사용
- bn = True 면 batch-normalization 포함
- act = None 을 주면 Activation 생략
'''
class BasicBlock(nn.Sequential):
    def __init__(
            self, conv, in_channels, out_channels, kernel_size,
            stride=1, bias=False, bn=True, act=nn.ReLU(True)):

        m = [conv(in_channels, out_channels, kernel_size, bias=bias)]
        if bn:
            m.append(nn.BatchNorm2d(out_channels))
        if act is not None:
            m.append(act)

        super(BasicBlock, self).__init__(*m)    # list에 담은 모듈들을 Sequential에 전달 → 내부적으로 순차 연결

'''
role: 2개의 Conv(+selective BN)와 ReLU 사이의 local skip이 있는 표준 Residual block
- res_scale로 잔차 출력을 축소하여 깊은 네트워크 학습 안정화
- input/output의 channel은 동일(n_feats)
- BN은 Default=False : EDSR proposed
'''
class ResidualBlock(nn.Module):
    def __init__(
        self, conv, n_feats, kernel_size,
        bias=True, bn=False, act=nn.ReLU(True), res_scale=1):

        super(ResidualBlock, self).__init__()
        self.res_scale = res_scale

        m = []
        for i in range(2):
            m.append(conv(n_feats, n_feats, kernel_size, bias=bias))
            if bn:
                m.append(nn.BatchNorm2d(n_feats))
            if i == 0:
                m.append(act)
        self.body = nn.Sequential(*m)


    def forward(self, x):
        res = self.body(x).mul(self.res_scale)
        res += x
        return res

'''
role: sub-pixel convolution(PixelShuffle)로 scale upsample
process
    - scale이 2의 거듭제곱이면 단계적으로 x2 upsample을 반복해 목표 배율에 도달
    - scale==3이면 한 번에 x3 upsample
    - 각 단계에서 conv의 output channel을 scale^2 * n_feats 로 만들어 PixelShuffle에 맞춤
option
    - bn=True면 각 단계 뒤에 BN 추가
    - act='relu' 또는 'prelu' 지정 시 단계별 활성화 추가 (default=unactivated)
warning
    - 2의 거듭제곱 or 3 외에는 NotImplementedError
    - 최종 출력 채널 수 조정은 Tail 쪽의 최종 Conv에서 처리
'''
class Upsampler(nn.Sequential):
    def __init__(self, conv, scale, n_feats, bn=False, act=False, bias=True):
        m = []
        if (scale & (scale - 1)) == 0:    # Is scale = 2^n?
            for _ in range(int(math.log(scale, 2))):
                m.append(conv(n_feats, 4 * n_feats, 3, bias))
                m.append(nn.PixelShuffle(2))
                if bn:
                    m.append(nn.BatchNorm2d(n_feats))
                if act == 'relu':
                    m.append(nn.ReLU(True))
                elif act == 'prelu':
                    m.append(nn.PReLU(n_feats))
        elif scale == 3:
            m.append(conv(n_feats, 9 * n_feats, 3, bias))
            m.append(nn.PixelShuffle(3))
            if bn:
                m.append(nn.BatchNorm2d(n_feats))
            if act == 'relu':
                m.append(nn.ReLU(True))
            elif act == 'prelu':
                m.append(nn.PReLU(n_feats))
        else:
            raise NotImplementedError

        super(Upsampler, self).__init__(*m)

