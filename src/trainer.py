from decimal import Decimal

import utility

import torch
import torch.nn.utils as utils
from tqdm import tqdm

class Trainer():
    def __init__(self, args, loader, my_model, my_loss, ckp):
        self.args = args
        self.scale = args.scale
        self.ckp = ckp
        self.loader_train = loader.loader_train
        self.loader_test = loader.loader_test
        self.model = my_model
        self.loss = my_loss
        self.optimizer = utility.make_optimizer(args, self.model)

        if (not self.args.test_only) and (self.args.load != ''):
            self.optimizer.load(ckp.dir, epoch=len(ckp.log))

        self.error_last = 1e8

    def train(self):
        self.loss.step()
        epoch = self.optimizer.get_last_epoch() + 1
        lr = self.optimizer.get_lr()

        self.ckp.write_log(
            '[Epoch {}]\tLearning rate: {:.2e}'.format(epoch, Decimal(lr))
        )
        self.loss.start_log()
        self.model.train()

        timer_data, timer_model = utility.timer(), utility.timer()
        # TEMP
        self.loader_train.dataset.set_scale(0)
        for batch, (lr, hr, _,) in enumerate(self.loader_train):
            lr, hr = self.prepare(lr, hr)
            timer_data.hold()
            timer_model.tic()

            self.optimizer.zero_grad()
            sr = self.model(lr, 0)
            loss = self.loss(sr, hr)
            loss.backward()
            if self.args.clip > 0:
                utils.clip_grad_value_(
                    self.model.parameters(),
                    self.args.clip
                )
            self.optimizer.step()

            timer_model.hold()

            if (batch + 1) % self.args.print_every == 0:
                self.ckp.write_log('[{}/{}]\t{}\t{:.1f}+{:.1f}s'.format(
                    (batch + 1) * self.args.batch_size,
                    len(self.loader_train.dataset),
                    self.loss.display_loss(batch),
                    timer_model.release(),
                    timer_data.release()))

            timer_data.tic()

        self.loss.end_log(len(self.loader_train))
        self.error_last = self.loss.log[-1, -1]
        self.optimizer.schedule()

    def test(self):
        torch.set_grad_enabled(False)

        if self.args.test_only:
            epoch = 0
        else:
            epoch = self.optimizer.get_last_epoch()

        self.ckp.write_log('\nEvaluation:')
        self.ckp.add_log(
            torch.zeros(1, len(self.loader_test), len(self.scale))
        )
        # --- FSIM add: FSIM 로그 버퍼도 동일 shape으로 생성 ---
        if not hasattr(self.ckp, 'log_fsim') or self.ckp.log_fsim is None:
            pass # checkpoint __init__에서 self.log_fsim = torch.Tensor() 라면, cat 가능하도록 텐서 초기화만
        self.ckp.add_log_fsim(
            torch.zeros(1, len(self.loader_test), len(self.scale))
        )
        self.model.eval()

        timer_test = utility.timer()

        if self.args.save_results:
            self.ckp.begin_background()

        for idx_data, d in enumerate(self.loader_test):
            for idx_scale, scale in enumerate(self.scale):
                d.dataset.set_scale(idx_scale)

                # --- Edge metric: test_only + edge_metric일 때만 활성화 ---
                use_edge_metric = getattr(self.args, 'edge_metric', False) and self.args.test_only
                if use_edge_metric:
                    if self.args.cpu:
                        device = torch.device('cpu')
                    else:
                        if torch.cuda.is_available():
                            device = torch.device('cuda')
                        else:
                            device = torch.device('cpu')

                    edge_metric = utility.LaplacianEdgeMetric(
                        scale=scale,
                        rgb_range=self.args.rgb_range,
                        dataset=d,
                        device=device,
                    )
                    edge_sum = 0.0
                    edge_count = 0
                else:
                    edge_metric = None

                for lr, hr, filename in tqdm(d, ncols=80):
                    lr, hr = self.prepare(lr, hr)
                    sr = self.model(lr, idx_scale)
                    sr = utility.quantize(sr, self.args.rgb_range)

                    save_list = [sr]
                    # --- PSNR add: PSNR 누적 ---
                    self.ckp.log[-1, idx_data, idx_scale] += utility.calc_psnr(
                        sr, hr, scale, self.args.rgb_range, dataset=d
                    )

                    # --- FSIM add: FSIM 누적 ---
                    fsim_val = utility.calc_fsim(
                        sr, hr, self.args.rgb_range, dataset=d
                    )
                    self.ckp.log_fsim[-1, idx_data, idx_scale] += fsim_val

                    # --- Edge_metric add: Edge_metric 누적 ---
                    if edge_metric is not None:
                        edge_val = edge_metric(sr, hr)
                        edge_sum += edge_val
                        edge_count += 1

                    if self.args.save_gt:
                        save_list.extend([lr, hr])

                    if self.args.save_results:
                        self.ckp.save_results(d, filename[0], save_list, scale)
                # --- PSNR add: PSNR average/best compute ---
                self.ckp.log[-1, idx_data, idx_scale] /= len(d)
                best_psnr = self.ckp.log.max(0)
                # --- FSIM add: FSIM average/best compute ---
                self.ckp.log_fsim[-1, idx_data, idx_scale] /= len(d)
                best_fsim = self.ckp.log_fsim.max(0)
                # --- PSNR add: log print PSNR ---
                self.ckp.write_log(
                    '[{} x{}]\tPSNR: {:.3f} (Best: {:.3f} @epoch {})'.format(
                        d.dataset.name,
                        scale,
                        self.ckp.log[-1, idx_data, idx_scale],
                        best_psnr[0][idx_data, idx_scale],
                        best_psnr[1][idx_data, idx_scale] + 1
                    )
                )
                # --- FSIM add: log print FSIM ---
                self.ckp.write_log(
                    '[{} x{}]\tFSIM: {:.4f} (Best: {:.4f} @epoch {})'.format(
                        d.dataset.name,
                        scale,
                        self.ckp.log_fsim[-1, idx_data, idx_scale],
                        best_fsim[0][idx_data, idx_scale],
                        best_fsim[1][idx_data, idx_scale] + 1
                    )
                )

                # --- Edge metric add: log print Edge metric ---
                if edge_metric is not None and edge_count > 0:
                    edge_avg = edge_sum / edge_count
                    self.ckp.write_log(
                        '[{} x{}]\tEdge(L1-Laplacian): {:.6f}'.format(
                            d.dataset.name,
                            scale,
                            edge_avg
                        )
                    )

        self.ckp.write_log('Forward: {:.2f}s\n'.format(timer_test.toc()))
        self.ckp.write_log('Saving...')

        if self.args.save_results:
            self.ckp.end_background()

        if not self.args.test_only:
            is_best_psnr = (best_psnr[1][0, 0] + 1 == epoch)
            is_best_fsim = (best_fsim[1][0, 0] + 1 == epoch)

            if self.args.best_metric == 'psnr':
                is_best = is_best_psnr
            elif self.args.best_metric == 'fsim':
                is_best = is_best_fsim
            elif self.args.best_metric == 'either':
                is_best = is_best_psnr or is_best_fsim
            elif self.args.best_metric == 'both':
                is_best = is_best_psnr and is_best_fsim
            else:
                is_best = is_best_psnr  # fallback
            self.ckp.save(self, epoch, is_best=is_best)

        self.ckp.write_log(
            'Total: {:.2f}s\n'.format(timer_test.toc()), refresh=True
        )

        torch.set_grad_enabled(True)

    def prepare(self, *args):
        if self.args.cpu:
            device = torch.device('cpu')
        else:
            if torch.cuda.is_available():
                device = torch.device('cuda')
            else:
                device = torch.device('cpu')
        def _prepare(tensor):
            if self.args.precision == 'half': tensor = tensor.half()
            return tensor.to(device)

        return [_prepare(a) for a in args]

    def terminate(self):
        if self.args.test_only:
            self.test()
            return True
        else:
            epoch = self.optimizer.get_last_epoch() + 1
            return epoch >= self.args.epochs