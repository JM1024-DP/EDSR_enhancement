import os
import math
import time
import datetime
import numpy as np
import imageio

from multiprocessing import Process
from multiprocessing import Queue

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim
import torch.optim.lr_scheduler as lrs
import torch.nn.functional as F

try:
    import piq
except ImportError:
    piq = None

'''
Timer class
- 학습 시간 측정시 각 epoch의 시간을 합산 및 평균낼 때 사용
'''
class timer():  # 시간 측정용 Utility
    def __init__(self):
        self.acc = 0
        self.tic()

    def tic(self):  # 현재 시각 저장
        self.t0 = time.time()

    def toc(self, restart=False):  # 지난 시간 계산
        diff = time.time() - self.t0
        if restart: self.t0 = time.time()
        return diff

    def hold(self):  # 누적 시간에 더함
        self.acc += self.toc()

    def release(self):  # 누적 시간 반환 후 초기화
        ret = self.acc
        self.acc = 0
        return ret

    def reset(self):  # 누적 시간 초기화
        self.acc = 0

'''
Gray scale image save function
- write_tensor_image(filename, tensor)
- pytorch tensor를 이미지 파일로 저장하는 함수
'''
def write_tensor_image(filename, tensor):
    # → CPU로, 수치 범위 정리 [0,1] → 255 scale
    t = tensor.detach().cpu()
    if t.dtype.is_floating_point:
        t = t.clamp(0, 1) * 255.0
    t = t.round().to(dtype=torch.uint8)
    arr = t.numpy()

    # → CHW → HWC
    if arr.ndim == 3 and arr.shape[0] in (1, 3):  # CHW
        arr = np.transpose(arr, (1, 2, 0))  # HWC

    # → 1채널(H, W, 1) → (H, W)
    if arr.ndim == 3 and arr.shape[2] == 1:
        arr = arr[:, :, 0]
    imageio.imwrite(filename, arr)

'''
Background save process function
- 여러 프로세스가 동시에 이미지 저장을 수행하도록 설계
- 이미지 저장이 병렬 처리되어 I/O 병목을 줄임
'''
def bg_target(queue):
    while True:
        if not queue.empty():
            filename, tensor = queue.get()
            if filename is None: break  # 종료 신호
            write_tensor_image(filename, tensor)

'''
ModelProfiler class
- 모델의 파라미터 수 / FLOPs 등을 계산하고, checkpoint를 로그로 남김
- args.scale 가 list이므로, 현재 사용 scale을 하나 선택(다중 선택시 첫 번째 scale 사용)
- Conv2d / Linear 기준 FLOPs rough 계산.
    - 입력: 1 x n_colors x (LR_H) x (LR_W)
        (여기서 LR_H/W는 args.patch_size(=HR)와 args.scale로부터 계산)
    - 결과: forward 한 번 기준 FLOPs 개수(int)
    - Conv FLOPs: 2 * Cout * Hout * Wout * (Cin/groups * Kh * Kw)
    - Linear FLOPs: 2 * in_features * out_features per sample
- 파라미터 수 + FLOPs를 항상 로그로 남김.
    - log 경로: checkpoint.write_log → ./run/<save>/log.txt
    - scale, HR/LR patch 크기를 메시지에 함께 표기
'''
class ModelProfiler:
    def __init__(self, model: nn.Module, args, checkpoint=None):
        self.model = model
        self.args = args
        self.ckp = checkpoint

    def count_trainable_params(self) -> int:    # requires_grad=True 인 파라미터 수 합산
        return sum(p.numel() for p in self.model.parameters() if p.requires_grad)

    def _get_current_scale(self) -> int:
        scale_val = getattr(self.args, "scale", [4])

        if isinstance(scale_val, (list, tuple)):
            if len(scale_val) == 0:
                return 1
            return int(scale_val[0])
        else:
            return int(scale_val)

    def count_flops(self) -> int:    # FLOPs 계산
        model = self.model
        args = self.args

        device = getattr(model, "device", torch.device("cpu"))

        scale = self._get_current_scale()
        patch_hr = getattr(args, "patch_size", 48)
        patch_lr_h = patch_hr // scale
        patch_lr_w = patch_hr // scale

        c = getattr(args, "n_colors", 3)
        x = torch.zeros(1, c, patch_lr_h, patch_lr_w, device=device)

        conv_flops = 0.0
        linear_flops = 0.0

        def conv_hook(m: nn.Conv2d, inp, out):
            nonlocal conv_flops
            x_in = inp[0]
            x_out = out

            batch_size = x_in.shape[0]
            Cin = m.in_channels
            Cout = m.out_channels
            Kh, Kw = m.kernel_size
            groups = m.groups
            Hout = x_out.shape[2]
            Wout = x_out.shape[3]

            # Conv FLOPs: 2 * Cout * Hout * Wout * (Cin/groups * Kh * Kw)
            flops_per_position = 2.0 * (Cin / groups) * Kh * Kw
            conv_flops_here = (
                batch_size * Cout * Hout * Wout * flops_per_position
            )

            conv_flops += float(conv_flops_here)

        def linear_hook(m: nn.Linear, inp, out):
            nonlocal linear_flops
            x_in = inp[0]
            batch_size = x_in.shape[0]
            in_features = m.in_features
            out_features = m.out_features

            # Linear FLOPs: 2 * in_features * out_features per sample
            flops_here = batch_size * 2.0 * in_features * out_features
            linear_flops += float(flops_here)

        hooks = []
        try:
            for m in model.modules():
                if isinstance(m, nn.Conv2d):
                    hooks.append(m.register_forward_hook(conv_hook))
                elif isinstance(m, nn.Linear):
                    hooks.append(m.register_forward_hook(linear_hook))

            training = model.training
            model.eval()

            idx_scale = getattr(model, "idx_scale", 0)
            with torch.no_grad():
                _ = model(x, idx_scale)

            model.train(training)
        finally:
            for h in hooks:
                h.remove()

        total_flops = conv_flops + linear_flops
        return int(total_flops)

    # ---------------- 로그 남기기 ----------------
    def log_summary(self):
        try:
            n_params = self.count_trainable_params()
            flops = self.count_flops()

            self.ckp.write_log(
                f'Params (trainable): {n_params:,} ({n_params / 1e6:.3f} M)'
            )
            self.ckp.write_log(
                f'FLOPs per forward {flops / 1e9:.3f} GFLOPs'
            )
        except Exception as e:
            self.ckp.write_log(f'[WARN] ModelProfiler failed: {e}')

'''
checkpoint class
- 학습 중간중간 모델, 로그, 결과 이미지 등을 저장하는 핵심 class
- 학습 중 생성된 SR 이미지들을 resluts-* 폴더에 자동 저장
- psnr_log.pt, log.txt, config.txt 등 관리 파일도 자동 기록
'''
class checkpoint():
    def __init__(self, args):  # 저장 디렉터리 설정 및 로그 초기화
        self.args = args
        self.ok = True
        self.log_psnr = torch.Tensor()
        self.log_fsim = torch.Tensor()
        self.log = self.log_psnr
        now = datetime.datetime.now().strftime('%Y-%m-%d-%H:%M:%S')

        if not args.load:
            if not args.save:
                args.save = now
            self.dir = os.path.join('.', 'run', args.save)
        else:
            self.dir = os.path.join('.', 'run', args.load)
            if os.path.exists(self.dir):
                self.log_psnr = torch.load(self.get_path('psnr_log.pt'))
                self.log = self.log_psnr
                print('Continue from epoch {}...'.format(len(self.log_psnr)))
            else:
                args.load = ''

        if args.reset:
            os.system('rm -rf ' + self.dir)
            args.load = ''

        os.makedirs(self.dir, exist_ok=True)
        os.makedirs(self.get_path('model'), exist_ok=True)
        for d in args.data_test:
            os.makedirs(self.get_path('results-{}'.format(d)), exist_ok=True)

        open_type = 'a' if os.path.exists(self.get_path('log.txt')) else 'w'
        self.log_file = open(self.get_path('log.txt'), open_type)
        with open(self.get_path('config.txt'), open_type) as f:
            f.write(now + '\n\n')
            for arg in vars(args):
                f.write('{}: {}\n'.format(arg, getattr(args, arg)))
            f.write('\n')

        self.n_processes = 8

    def get_path(self, *subdir):  # 경로 조합
        return os.path.join(self.dir, *subdir)

    def save(self, trainer, epoch, is_best=False):  # model, loss, PSNR log 저장
        trainer.model.save(self.get_path('model'), epoch, is_best=is_best)
        trainer.loss.save(self.dir)
        trainer.loss.plot_loss(self.dir, epoch)

        self.plot_psnr(epoch)
        self.plot_fsim(epoch)  # FSIM plot 추가
        trainer.optimizer.save(self.dir)
        torch.save(self.log_psnr, self.get_path('psnr_log.pt'))
        torch.save(self.log_fsim, self.get_path('fsim_log.pt'))

    def add_log_psnr(self, log):  # PSNR log 추가
        self.log_psnr = torch.cat([self.log_psnr, log])

    def add_log_fsim(self, log):  # FSIM log 추가
        self.log_fsim = torch.cat([self.log_fsim, log])

    def add_log(self, log):       # ← trainer.py 호환용
        # 기존 EDSR 코드에서 쓰던 인터페이스 맞춰주기
        if self.log_psnr.numel() == 0:
            self.log_psnr = log
        else:
            self.log_psnr = torch.cat([self.log_psnr, log])
        self.log = self.log_psnr

    def write_log(self, log, refresh=False):  # console 및 file log print
        print(log)
        self.log_file.write(log + '\n')
        if refresh:
            self.log_file.close()
            self.log_file = open(self.get_path('log.txt'), 'a')

    def done(self):
        self.log_file.close()
    '''
    self.plot_metric(self.log_psnr, epoch, 'PSNR')
    self.plot_metric(self.log_fsim, epoch, 'FSIM')
    '''
    def plot_psnr(self, epoch):
        # PSNR 로그(self.log_psnr)를 이용해 PSNR vs Epoch 그래프 저장
        self.plot_metric(self.log_psnr, epoch, 'PSNR')

    def plot_fsim(self, epoch):
        # FSIM 로그(self.log_fsim)를 이용해 FSIM vs Epoch 그래프 저장
        self.plot_metric(self.log_fsim, epoch, 'FSIM')

    def plot_metric(self, tensor, epoch, metric_name):
        if tensor.numel() == 0 or epoch == 0:   # 로그가 비었거나 epoch 0일 경우 그래프 생략
            return

        axis = np.linspace(1, epoch, epoch)
        ylabel = metric_name.upper()

        for idx_data, d in enumerate(self.args.data_test):
            fig = plt.figure()
            plt.title(f'{metric_name} on {d}')
            for idx_scale, scale in enumerate(self.args.scale):
                plt.plot(
                    axis,
                    tensor[:, idx_data, idx_scale].cpu().numpy(),
                    label=f'Scale {scale}'
                )
            plt.legend()
            plt.xlabel('Epochs')
            plt.ylabel(ylabel)
            plt.grid(True)
            plt.tight_layout()
            plt.savefig(self.get_path(f'{metric_name.lower()}_{d}.pdf'))
            plt.close(fig)

    # 이미지 저장 프로세스
    def begin_background(self):
        self.queue = Queue()
        self.process = [
            Process(target=bg_target, args=(self.queue,)) \
            for _ in range(self.n_processes)
        ]
        for p in self.process: p.start()

    def end_background(self):
        for _ in range(self.n_processes): self.queue.put((None, None))
        while not self.queue.empty(): time.sleep(1)
        for p in self.process: p.join()

    # 결과 이미지를 Queue에 넣어 임시 저장
    def save_results(self, dataset, filename, save_list, scale):
        if self.args.save_results:
            filename = self.get_path(
                'results-{}'.format(dataset.dataset.name),
                '{}_x{}_'.format(filename, scale)
            )

            postfix = ('SR', 'LR', 'HR')
            for v, p in zip(save_list, postfix):
                normalized = v[0].mul(255 / self.args.rgb_range)
                tensor_cpu = normalized.byte().cpu()
                self.queue.put(('{}{}.png'.format(filename, p), tensor_cpu))

''' 
quantize function
- image tensor를 정수화(quantize)하여 pixel 범위를 정규화
- rgb_range가 1~255로 주어질 때 픽셀 단위 변환용
'''
def quantize(img, rgb_range):
    pixel_range = 255 / rgb_range
    return img.mul(pixel_range).clamp(0, 255).round().div(pixel_range)

''' 
Calculation PSNR 핵심 metric function
- PSNR 계산 함수
- sr: super-resolved image
- hr: high-res image (ground truth)
- scale: factor of super-resolution
- rgb_range: pixel range of input image
- dataset: dataset class (for benchmark mode)
- benchmark: benchmark mode (True or False)
- shave: border width of SR image
- convert: color conversion (YCbCr to RGB)
    Process
    - diff = (sr - hr) / rgb_range
    - benchmark mode에서는 Y(밝기) channel 기준으로 계산
    - 외곽 부분(shave) 제거 후 MSE 계산
    - PSNR = -10 * log10(MSE) 반환
'''
def calc_psnr(sr, hr, scale, rgb_range, dataset=None):
    if hr.nelement() == 1: return 0

    diff = (sr - hr) / rgb_range
    if dataset and dataset.dataset.benchmark:
        shave = scale
        if diff.size(1) > 1:
            gray_coeffs = [65.738, 129.057, 25.064]
            convert = diff.new_tensor(gray_coeffs).view(1, 3, 1, 1) / 256
            diff = diff.mul(convert).sum(dim=1)
    else:
        shave = scale + 6

    valid = diff[..., shave:-shave, shave:-shave]
    mse = valid.pow(2).mean()
    return -10 * math.log10(mse)

'''
Calculation FSIM 핵심 metric function
- (0~1)에 가까울 수록 유사도가 높음
- 입력 tensor sr, hr: [N, C, H, W], 범위는 rgb_range
- rgb_range → 0~1 정규화
- PSNR에서 쓰던 계수를 동일하게 사용
'''
def calc_fsim(sr, hr, rgb_range, dataset=None):
    if piq is None:
        return 0.0
    if sr.dim() == 3:
        sr = sr.unsqueeze(0)
    if hr.dim() == 3:
        hr = hr.unsqueeze(0)

    sr_n = sr / rgb_range
    hr_n = hr / rgb_range
    # 벤치마크 모드에서 Y 채널로 맞춰 계산하고 싶다면(PSNR 로직과 일관)
    if dataset and hasattr(dataset, 'dataset') and getattr(dataset.dataset, 'benchmark', False):
        if sr_n.size(1) > 1:    # Gray scale mode
            gray_coeffs = [65.738, 129.057, 25.064]
            convert = sr_n.new_tensor(gray_coeffs).view(1, 3, 1, 1) / 256.0
            sr_y = (sr_n * convert).sum(dim=1, keepdim=True)
            hr_y = (hr_n * convert).sum(dim=1, keepdim=True)
        else:
            sr_y, hr_y = sr_n, hr_n
        return piq.fsim(sr_y, hr_y, data_range=1.0).item()
    else:                       # Color scale mode
        return piq.fsim(sr_n, hr_n, data_range=1.0).item()
'''
Laplacian edge metric class
: HR/SR의 Laplacian edge map을 기준으로 L1 차이를 계산 metric
metric = LaplacianEdgeMetric(scale, rgb_range, dataset=d)
edge_diff = metric(sr, hr)  # float (minimize is good)
- _to_gray: Y(or gray) channel 기준으로 edge를 뽑기 위한 func.
: img: [N, C, H, W], 값 범위: rgb_range
- edge_map: Laplacian edge map 계산
- __call__: Edge map 기준 L1 차이값 산출
'''

class LaplacianEdgeMetric:
    def __init__(self, scale, rgb_range, dataset=None, device=None):
        self.scale = scale
        self.rgb_range = rgb_range
        self.dataset = dataset

        # device 자동 설정 (sr/hr과 같은 곳으로 보낼 것)
        if device is None:
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.device = device

        # Laplacian kernel
        kernel = torch.tensor([[0, -1, 0],
                               [-1, 4, -1],
                               [0, -1, 0]], dtype=torch.float32)
        self.kernel = kernel.view(1, 1, 3, 3).to(self.device)

    def _to_gray(self, img):
        x = img / self.rgb_range  # 0~1

        # benchmark 모드면 PSNR의 Y계수와 통일
        if (self.dataset is not None and
            hasattr(self.dataset, 'dataset') and
            getattr(self.dataset.dataset, 'benchmark', False)):

            if x.size(1) > 1:
                gray_coeffs = [65.738, 129.057, 25.064]
                convert = x.new_tensor(gray_coeffs).view(1, 3, 1, 1) / 256
                x = x.mul(convert).sum(dim=1, keepdim=True)  # [N,1,H,W]
            else:
                pass
        else:
            # 일반 모드: 채널 평균
            if x.size(1) > 1:
                x = x.mean(dim=1, keepdim=True)  # [N,1,H,W]
            else:
                pass

        return x  # [N,1,H,W]

    def edge_map(self, img):
        img = img.to(self.device)
        gray = self._to_gray(img)  # [N,1,H,W]

        if (self.dataset is not None and
            hasattr(self.dataset, 'dataset') and
            getattr(self.dataset.dataset, 'benchmark', False)):
            shave = self.scale
        else:
            shave = self.scale + 6

        # padding=1로 크기 유지 후 가장자리 자르기
        edge = F.conv2d(gray, self.kernel, padding=1)
        edge = edge[..., shave:-shave, shave:-shave]

        return edge

    def __call__(self, sr, hr):
        if hr.nelement() == 1:
            return 0.0

        edge_sr = self.edge_map(sr)  # [N,1,H',W']
        edge_hr = self.edge_map(hr)

        diff = (edge_sr - edge_hr).abs().mean()  # scalar tensor
        return diff.item()

'''
PyTorch optimizer + scheduler
- args.optimizer: optimizer type (SGD, ADAM, RMSprop) 중 선택
- args.decay, args.gamma 로 학습률 감소 스케줄 설정
'''
def make_optimizer(args, target):
    # optimizer
    trainable = filter(lambda x: x.requires_grad, target.parameters())
    kwargs_optimizer = {'lr': args.lr, 'weight_decay': args.weight_decay}

    if args.optimizer == 'SGD':
        optimizer_class = optim.SGD
        kwargs_optimizer['momentum'] = args.momentum
    elif args.optimizer == 'ADAM':
        optimizer_class = optim.Adam
        kwargs_optimizer['betas'] = args.betas
        kwargs_optimizer['eps'] = args.epsilon
    elif args.optimizer == 'RMSprop':
        optimizer_class = optim.RMSprop
        kwargs_optimizer['eps'] = args.epsilon

    # scheduler
    milestones = list(map(lambda x: int(x), args.decay.split('-')))
    kwargs_scheduler = {'milestones': milestones, 'gamma': args.gamma}
    scheduler_class = lrs.MultiStepLR

    '''Optimizer를 상속하여 학습률 스케줄러 및 저장 기능을 추가로 구현'''
    class CustomOptimizer(optimizer_class):
        def __init__(self, *args, **kwargs):
            super(CustomOptimizer, self).__init__(*args, **kwargs)

        def _register_scheduler(self, scheduler_class, **kwargs):
            self.scheduler = scheduler_class(self, **kwargs)

        def save(self, save_dir):
            torch.save(self.state_dict(), self.get_dir(save_dir))

        def load(self, load_dir, epoch=1):
            self.load_state_dict(torch.load(self.get_dir(load_dir)))
            if epoch > 1:
                for _ in range(epoch): self.scheduler.step()

        def get_dir(self, dir_path):
            return os.path.join(dir_path, 'optimizer.pt')

        def schedule(self):
            self.scheduler.step()

        def get_lr(self):
            return self.scheduler.get_last_lr()[0]
            # modify: .get_lr → .get_last_lr (10/11)

        def get_last_epoch(self):
            return self.scheduler.last_epoch

    optimizer = CustomOptimizer(trainable, **kwargs_optimizer)
    optimizer._register_scheduler(scheduler_class, **kwargs_scheduler)
    return optimizer