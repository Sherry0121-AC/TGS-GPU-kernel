import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from trainer import Trainer
import utils
import time
trainer = None

import torch
import argparse
import torch.backends.cudnn as cudnn
import torch.multiprocessing as mp
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np

latencies = []

# ---------------------------------------------------------
# Inference arguments（接口与训练脚本保持一致）
# ---------------------------------------------------------
parser = argparse.ArgumentParser(
    description='PyTorch ImageNet Inference',
    formatter_class=argparse.ArgumentDefaultsHelpFormatter
)

parser.add_argument('--train-dir', default=os.path.expanduser('~/imagenet/val'),
                    help='path to inference data (ImageFolder)')
parser.add_argument('--batch-size', type=int, default=32,
                    help='input batch size for inference')

parser.add_argument('--no-cuda', action='store_true', default=False,
                    help='disables CUDA inference')
parser.add_argument('--seed', type=int, default=42,
                    help='random seed')
parser.add_argument('--model', type=str, default='resnet50',
                    help='model to benchmark')
parser.add_argument('--iterations', type=int, default=1000000,
                    help='number of batches to run')

# TGS / Trainer related
parser.add_argument('--scheduler_ip', type=str, required=True)
parser.add_argument('--scheduler_port', type=int, default=6889)
parser.add_argument('--trainer_port', type=int)
parser.add_argument('--job_id', type=int, default=-1)



# ---------------------------------------------------------
# 单个 epoch 的推理循环，与训练脚本逻辑保持一致
# ---------------------------------------------------------
def infer(epoch):
    model.eval()

    last_timestamp = time.time()

    # 计算当前epoch需要处理的batch数量
    batches_this_epoch = min(len(train_loader), args.iterations)
    
    with torch.no_grad(), tqdm(
        total=batches_this_epoch,
        desc='Infer Epoch     #{}'.format(epoch + 1),  # ★ 与训练脚本格式保持一致
        disable=not verbose
    ) as t:

        for batch_idx, (data, target) in enumerate(train_loader):
            # 满足 iteration 后退出
            if args.iterations <= 0:
                if args.cuda:
                    torch.cuda.synchronize()
                break

            if args.cuda:
                data = data.cuda(non_blocking=True)

            # forward only
            _ = model(data)

            # update progress bar
            t.update(1)

            # 汇报给 Trainer（务必要保持，否则 worker 统计不到）
            timestamp = time.time()
            batch_latency = timestamp - last_timestamp
            latencies.append(batch_latency)
            trainer.record(timestamp - last_timestamp)
            last_timestamp = timestamp
            
            # ★ 关键修正：在记录完成后才减少iterations
            args.iterations -= 1
            
            # 如果iterations为0，提前退出
            if args.iterations <= 0:
                if args.cuda:
                    torch.cuda.synchronize()
                break

# ---------------------------------------------------------
# Main
# ---------------------------------------------------------
if __name__ == '__main__':
    args = parser.parse_args()

    start = time.time()
    # Environment（与训练脚本保持一致）
    args.cuda = not args.no_cuda and torch.cuda.is_available()

    torch.manual_seed(args.seed)
    if args.cuda:
        torch.cuda.manual_seed(args.seed)

    cudnn.benchmark = True

    resume_from_epoch = 0
    verbose = 1

    # DataLoader config（保持与训练脚本一致）
    kwargs = {
        'num_workers': 4,
        'pin_memory': True,
        'drop_last': True,   # ★ 与训练脚本一致
    } if args.cuda else {}

    if (kwargs.get('num_workers', 0) > 0 and hasattr(mp, '_supports_context') and
            mp._supports_context and 'forkserver' in mp.get_all_start_methods()):
        kwargs['multiprocessing_context'] = 'forkserver'

    # deterministic transform for inference
    train_dataset = datasets.ImageFolder(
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

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=False,  # ★ 推理时不需要shuffle
        **kwargs
    )

    torch.set_num_threads(4)

    # model（与训练脚本保持一致）
    model = getattr(models, args.model)()
    if args.cuda:
        model.cuda()

    # Trainer: 必须初始化，否则 worker 不能统计 finished_iterations
    trainer = Trainer(
        args.scheduler_ip,
        args.scheduler_port,
        utils.get_host_ip(),
        args.trainer_port,
        args.job_id,
        args.batch_size
    )

    # ★关键修正：与训练脚本保持完全一致的epoch计算逻辑
    args.epochs = args.iterations // len(train_loader) + 1
    for epoch in range(resume_from_epoch, args.epochs):
        infer(epoch)
        
        # 如果iterations已经用完，提前结束
        if args.iterations <= 0:
            break

    trainer.close()

    np.save(f"infer_latency_{args.job_id}.npy", np.array(latencies))
    print(f"Saved latency profile to infer_latency_{args.job_id}.npy")

    end = time.time()
    jct = end - start
    print(f"[Inference] JCT = {jct:.3f} seconds")

    with open(f"jct_infer_{args.job_id}.txt", "w") as f:
        f.write(str(jct))