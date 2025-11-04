import torch
from importlib import import_module
from torch.utils.data import dataloader
from torch.utils.data import ConcatDataset

import random
import numpy as np
import skimage.color as sc

# This is a simple wrapper function for ConcatDataset
class MyConcatDataset(ConcatDataset):
    def __init__(self, datasets):
        super(MyConcatDataset, self).__init__(datasets)
        self.train = datasets[0].train

    def set_scale(self, idx_scale):
        for d in self.datasets:
            if hasattr(d, 'set_scale'): d.set_scale(idx_scale)

class Data:
    def __init__(self, args):
        self.loader_train = None


        if not args.test_only:
            datasets = []
            for d in args.data_train:   # 예: ['Local']
                m = import_module(f'data.{d.lower()}')  # data/eagle.py
                ds_class = getattr(m, d)               # class Local
                datasets.append(ds_class(args, train=True, name=d))

            # multi-scale 학습까지 쓰고 싶으면
            self.loader_train = dataloader.DataLoader(
                MyConcatDataset(datasets),
                batch_size=args.batch_size,
                shuffle=True,
                pin_memory=not args.cpu,
                num_workers=args.n_threads,
            )

        self.loader_test = []
        for d in args.data_test:        # 예: ['Local']
            m = import_module(f'data.{d.lower()}')
            ds_class = getattr(m, d)
            test_set = ds_class(args, train=False, name=d)

            self.loader_test.append(
                dataloader.DataLoader(
                    test_set,
                    batch_size=1,
                    shuffle=False,
                    pin_memory=not args.cpu,
                    num_workers=args.n_threads,
                )
            )

#----------data.common.py-----------------
class data_common:
    def get_patch(*args, patch_size=96, scale=2, multi=False, input_large=False):
        ih, iw = args[0].shape[:2]

        if not input_large:
            p = scale if multi else 1
            tp = p * patch_size
            ip = tp // scale
        else:
            tp = patch_size
            ip = patch_size

        ix = random.randrange(0, iw - ip + 1)
        iy = random.randrange(0, ih - ip + 1)

        if not input_large:
            tx, ty = scale * ix, scale * iy
        else:
            tx, ty = ix, iy

        ret = [
            args[0][iy:iy + ip, ix:ix + ip, :],
            *[a[ty:ty + tp, tx:tx + tp, :] for a in args[1:]]
        ]

        return ret


    def set_channel(*args, n_channels=3):
        def _set_channel(img):
            if img.ndim == 2:
                img = np.expand_dims(img, axis=2)

            c = img.shape[2]
            if n_channels == 1 and c == 3:
                img = np.expand_dims(sc.rgb2ycbcr(img)[:, :, 0], 2)
            elif n_channels == 3 and c == 1:
                img = np.concatenate([img] * n_channels, 2)

            return img
        return [_set_channel(a) for a in args]


    def np2Tensor(*args, rgb_range=255):
        def _np2Tensor(img):
            np_transpose = np.ascontiguousarray(img.transpose((2, 0, 1)))
            tensor = torch.from_numpy(np_transpose).float()
            tensor.mul_(rgb_range / 255)

            return tensor
        return [_np2Tensor(a) for a in args]


    def augment(*args, hflip=True, rot=True):
        hflip = hflip and random.random() < 0.5
        vflip = rot and random.random() < 0.5
        rot90 = rot and random.random() < 0.5

        def _augment(img):
            if hflip: img = img[:, ::-1, :]
            if vflip: img = img[::-1, :, :]
            if rot90: img = img.transpose(1, 0, 2)

            return img
        return [_augment(a) for a in args]