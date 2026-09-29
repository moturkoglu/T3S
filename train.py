"""Crop-type semantic segmentation on SwissCrop with U-TAE, trained with DDP.

--method t3s   Thermal Time Sampling (T3S)
--method utae  U-TAE baseline (uniform calendar sampling + day-of-year encoding)
"""
import argparse
import json
import os

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from src.dataset import BANDS, SwissCropDataset
from src.metrics import SegmentationMeter
from src.model.utae import UTAE
from src.weight_init import weight_init

parser = argparse.ArgumentParser()
parser.add_argument("--method", default="t3s", choices=["t3s", "utae"])
# data
parser.add_argument("--s2_dir", default="./data/sentinel2", help="folder with Sentinel-2 .zarr tiles")
parser.add_argument("--gt_dir", default="./data/Crop_GTs", help="folder with Crop_GTs_<year> subfolders")
parser.add_argument("--temp_dir", default="./data/Temp_Calendar", help="folder with <year> thermal-time calendar subfolders")
parser.add_argument("--label_sheet", default="label_sheet.csv")
parser.add_argument("--train_year", default=2021, type=int)
parser.add_argument("--val_year", default=2022, type=int)
parser.add_argument("--test_year", default=2023, type=int)
parser.add_argument("--train_dataset_portion", default=1.0, type=float)
parser.add_argument("--temporal_length", default=24, type=int)
# model
parser.add_argument("--encoder_widths", default=[128, 128, 128, 256], type=int, nargs="+")
parser.add_argument("--decoder_widths", default=[32, 64, 128, 256], type=int, nargs="+")
parser.add_argument("--out_conv", default=[32, 53], type=int, nargs="+")
parser.add_argument("--n_head", default=16, type=int)
parser.add_argument("--d_model", default=256, type=int)
parser.add_argument("--d_k", default=4, type=int)
parser.add_argument("--num_classes", default=53, type=int)
parser.add_argument("--ignore_index", default=0, type=int)
# training
parser.add_argument("--epochs", default=100, type=int)
parser.add_argument("--batch_size", default=8, type=int)
parser.add_argument("--lr", default=0.001, type=float)
parser.add_argument("--val_every", default=10, type=int)
parser.add_argument("--num_workers", default=8, type=int)
parser.add_argument("--seed", default=6666, type=int)
parser.add_argument("--res_dir", default="./results")


def iterate(model, loader, criterion, config, device, optimizer=None, scheduler=None, mode="train"):
    train = mode == "train"
    model.train(train)
    meter = SegmentationMeter(config.num_classes, config.ignore_index, device)
    for x, positions, y in loader:
        x, positions, y = x.to(device), positions.to(device), y.to(device)
        if config.method == "t3s":
            # T3S: temporal order comes from the thermal-time sampling, no explicit date encoding
            positions = torch.zeros_like(positions)
        with torch.set_grad_enabled(train):
            out = model(x, batch_positions=positions)
            loss = criterion(out, y)
        if train:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
        meter.add(out.detach(), y, loss.item(), calibration=not train)
    return meter.compute(mode)


def main(config):
    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    torch.cuda.manual_seed_all(config.seed)
    os.makedirs(config.res_dir, exist_ok=True)

    def make_loader(year, train):
        ds = SwissCropDataset(
            config.s2_dir,
            os.path.join(config.gt_dir, f"Crop_GTs_{year}"),
            os.path.join(config.temp_dir, str(year)),
            config.label_sheet,
            method=config.method,
            temporal_length=config.temporal_length,
            sample_percentage=config.train_dataset_portion if train else 1.0,
        )
        sampler = DistributedSampler(ds, shuffle=train)
        loader = DataLoader(ds, batch_size=config.batch_size, sampler=sampler, drop_last=train,
                            num_workers=config.num_workers, persistent_workers=config.num_workers > 0)
        return ds, sampler, loader

    dt_train, train_sampler, train_loader = make_loader(config.train_year, True)
    dt_val, _, val_loader = make_loader(config.val_year, False)
    dt_test, _, test_loader = make_loader(config.test_year, False)
    assert config.out_conv[-1] == config.num_classes >= dt_train.num_classes

    model = UTAE(
        input_dim=len(BANDS),
        encoder_widths=config.encoder_widths,
        decoder_widths=config.decoder_widths,
        out_conv=config.out_conv,
        n_head=config.n_head,
        d_model=config.d_model,
        d_k=config.d_k,
    ).to(device)
    model.apply(weight_init)
    model = nn.parallel.DistributedDataParallel(model, device_ids=[local_rank])

    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epochs, eta_min=0)
    weights = torch.ones(config.num_classes, device=device)
    weights[config.ignore_index] = 0
    criterion = nn.CrossEntropyLoss(weight=weights)

    if rank == 0:
        print(f"Train {len(dt_train)}, Val {len(dt_val)}, Test {len(dt_test)}")
        print("Trainable parameters:", sum(p.numel() for p in model.parameters() if p.requires_grad))
        with open(os.path.join(config.res_dir, "conf.json"), "w") as f:
            json.dump(vars(config), f, indent=4)

    def log(metrics):
        if rank == 0:
            print(", ".join(f"{k}: {v:.4f}" for k, v in metrics.items()), flush=True)

    trainlog, best_miou, best_epoch = {}, -1, None
    best_path = os.path.join(config.res_dir, "model.pth")
    for epoch in range(1, config.epochs + 1):
        train_sampler.set_epoch(epoch)
        if rank == 0:
            print(f"EPOCH {epoch}/{config.epochs}")
        metrics = iterate(model, train_loader, criterion, config, device, optimizer, scheduler, "train")
        log(metrics)

        if epoch % config.val_every == 0:
            val_metrics = iterate(model, val_loader, criterion, config, device, mode="val")
            test_metrics = iterate(model, test_loader, criterion, config, device, mode="test")
            log(val_metrics)
            log(test_metrics)
            metrics.update(val_metrics, **test_metrics)
            if rank == 0 and val_metrics["val_mIoU"] > best_miou:
                best_miou, best_epoch = val_metrics["val_mIoU"], epoch
                torch.save(model.module.state_dict(), best_path)

        if rank == 0:
            trainlog[epoch] = metrics
            with open(os.path.join(config.res_dir, "trainlog.json"), "w") as f:
                json.dump(trainlog, f, indent=4)

    dist.barrier()
    model.module.load_state_dict(torch.load(best_path, map_location=device))
    test_metrics = iterate(model, test_loader, criterion, config, device, mode="test")
    if rank == 0:
        test_metrics["best_epoch"] = best_epoch
        print(f"Best model (epoch {best_epoch}) on test:")
        log(test_metrics)
        with open(os.path.join(config.res_dir, "test_metrics.json"), "w") as f:
            json.dump(test_metrics, f, indent=4)
    dist.destroy_process_group()


if __name__ == "__main__":
    main(parser.parse_args())
