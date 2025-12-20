import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from trainer import Trainer
import utils
import time

import torch
import argparse
import torch.backends.cudnn as cudnn
import torch.multiprocessing as mp
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from torch.utils.data import Sampler
from tqdm import tqdm
import numpy as np

latencies = []


class PoissonBatchSampler(Sampler):
    """
    Yield a list of indices whose length is Poisson(μ) (clamped to [bs_min, bs_max]).
    Variable batch size per iteration, suitable for inference workload burstiness simulation.
    """
    def __init__(
        self,
        dataset_len: int,
        shuffle: bool,
        bs_mean: float,
        bs_min: int,
        bs_max: int,
        drop_last: bool = True,
        seed: int = 42,
    ):
        self.dataset_len = int(dataset_len)
        self.shuffle = bool(shuffle)
        self.bs_mean = float(bs_mean)
        self.bs_min = int(bs_min)
        self.bs_max = int(bs_max)
        self.drop_last = bool(drop_last)

        self.rng = np.random.default_rng(seed)
        self.base_indices = np.arange(self.dataset_len)

    def __iter__(self):
        indices = self.base_indices.copy()
        if self.shuffle:
            self.rng.shuffle(indices)

        i = 0
        while i < self.dataset_len:
            bs = int(self.rng.poisson(self.bs_mean))
            if bs < self.bs_min:
                bs = self.bs_min
            elif bs > self.bs_max:
                bs = self.bs_max

            j = i + bs
            if j <= self.dataset_len:
                yield indices[i:j].tolist()
                i = j
            else:
                if not self.drop_last and i < self.dataset_len:
                    yield indices[i:self.dataset_len].tolist()
                break

    def __len__(self):
        # only for tqdm display, rough estimate
        denom = max(self.bs_mean, 1.0)
        return max(1, int(self.dataset_len / denom))


def infer_loop(model, loader, trainer, args):
    model.eval()
    last_timestamp = time.time()

    total_steps = args.iterations  # strict run count
    with torch.no_grad(), tqdm(total=total_steps, desc='Infer', disable=not args.verbose) as t:
        data_iter = iter(loader)

        steps = 0
        while steps < total_steps:
            try:
                data, _target = next(data_iter)
            except StopIteration:
                # dataset exhausted; restart iterator (inference often repeats requests)
                data_iter = iter(loader)
                data, _target = next(data_iter)

            real_bs = int(data.size(0))

            if args.cuda:
                data = data.cuda(non_blocking=True)

            _ = model(data)

            if args.cuda:
                torch.cuda.synchronize()

            now = time.time()
            lat = now - last_timestamp
            latencies.append(lat)
            last_timestamp = now

            # IMPORTANT: report real batch size for this iteration (Poisson variable bs)
            trainer.record(lat, batch_size=real_bs)

            steps += 1
            t.update(1)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='PyTorch ImageNet Inference',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    parser.add_argument('--train-dir', default=os.path.expanduser('~/imagenet/val'),
                        help='path to inference data (ImageFolder)')
    parser.add_argument('--batch-size', type=int, default=32,
                        help='max batch size (used when poisson disabled; also upper cap check)')

    parser.add_argument('--no-cuda', action='store_true', default=False)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--model', type=str, default='resnet50')
    parser.add_argument('--iterations', type=int, default=100000,
                        help='number of iterations (batches) to run')

    # TGS / Trainer
    parser.add_argument('--scheduler_ip', type=str, required=True)
    parser.add_argument('--scheduler_port', type=int, default=6889)
    parser.add_argument('--trainer_port', type=int)
    parser.add_argument('--job_id', type=int, default=-1)

    # Poisson batch size
    parser.add_argument('--poisson-batch', action='store_true', default=False,
                        help='enable Poisson-distributed batch size per iteration')
    parser.add_argument('--bs-mean', type=float, default=4.0,
                        help='mean of Poisson batch size (μ)')
    parser.add_argument('--bs-min', type=int, default=1,
                        help='min batch size (clamp)')
    parser.add_argument('--bs-max', type=int, default=32,
                        help='max batch size (clamp)')
    parser.add_argument('--shuffle', action='store_true', default=False,
                        help='shuffle dataset order (only affects sampling order)')

    parser.add_argument('--verbose', type=int, default=1)

    args = parser.parse_args()

    # sanity checks for poisson parameters
    if args.poisson_batch:
        if args.bs_min < 1:
            raise ValueError('--bs-min must be >= 1')
        if args.bs_min > args.bs_max:
            raise ValueError('--bs-min must be <= --bs-max')
        # optional: ensure clamp doesn't exceed "declared max"
        if args.bs_max > args.batch_size:
            raise ValueError(f'--bs-max ({args.bs_max}) must be <= --batch-size ({args.batch_size})')

    start = time.time()

    args.cuda = (not args.no_cuda) and torch.cuda.is_available()
    torch.manual_seed(args.seed)
    if args.cuda:
        torch.cuda.manual_seed(args.seed)
    cudnn.benchmark = True

    # DataLoader kwargs
    kwargs = {'num_workers': 4, 'pin_memory': True} if args.cuda else {}
    if (kwargs.get('num_workers', 0) > 0 and hasattr(mp, '_supports_context') and
            mp._supports_context and 'forkserver' in mp.get_all_start_methods()):
        kwargs['multiprocessing_context'] = 'forkserver'

    # Dataset
    dataset = datasets.ImageFolder(
        args.train_dir,
        transform=transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
    )

    # DataLoader (IMPORTANT mutual exclusion rule)
    if args.poisson_batch:
        batch_sampler = PoissonBatchSampler(
            dataset_len=len(dataset),
            shuffle=args.shuffle,
            bs_mean=args.bs_mean,
            bs_min=args.bs_min,
            bs_max=args.bs_max,
            drop_last=True,
            seed=args.seed
        )
        loader = DataLoader(dataset, batch_sampler=batch_sampler, **kwargs)
    else:
        loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, drop_last=True, **kwargs)

    torch.set_num_threads(4)

    model = getattr(models, args.model)()
    if args.cuda:
        model.cuda()

    trainer = Trainer(
        args.scheduler_ip,
        args.scheduler_port,
        utils.get_host_ip(),
        args.trainer_port,
        args.job_id,
        args.batch_size  # default/max bs; per-iter we pass real bs to record()
    )

    infer_loop(model, loader, trainer, args)

    trainer.close()

    end = time.time()
    jct = end - start

    out_dir = "/cluster/backup_logs"
    os.makedirs(out_dir, exist_ok=True)

    out_path = os.path.join(out_dir, f"infer_latency_{args.job_id}.npy")
    np.save(out_path, np.array(latencies))
    print(f"[infer] Latency log saved: {out_path}")

    jct_path = os.path.join(out_dir, f"jct_infer_{args.job_id}.txt")
    with open(jct_path, "w") as f:
        f.write(str(jct))
    print(f"[infer] JCT saved: {jct_path}")