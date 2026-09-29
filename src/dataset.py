import os
import random

import numpy as np
import pandas as pd
import torch
import zarr
from torch.utils.data import Dataset

BANDS = ["s2_B02", "s2_B03", "s2_B04", "s2_B08", "s2_B05", "s2_B06", "s2_B07", "s2_B8A", "s2_B12"]
CHANNEL_MEAN = np.array([1962.10, 2106.59, 2028.38, 3797.36, 2430.80, 3380.80, 3681.89, 3851.88, 1582.97], dtype=np.float32)
CHANNEL_STD = np.array([5731.00, 5656.44, 5662.33, 5362.84, 5590.77, 5408.80, 5354.31, 5307.00, 5161.84], dtype=np.float32)


class SwissCropDataset(Dataset):
    """Sentinel-2 image time series over Switzerland with crop-type labels.

    method="t3s":  Thermal Time Sampling. Acquisitions are selected on the thermal-time
                   (growing degree) axis instead of the calendar axis.
    method="utae": Uniform sampling on the calendar axis, day-of-year positions.
    """

    def __init__(self, s2_dir, gt_dir, temp_dir, label_sheet, method="t3s", temporal_length=24, sample_percentage=1.0, seed=42):
        assert method in ("t3s", "utae")
        self.method = method
        self.temporal_length = temporal_length
        random.seed(seed)

        self.files = []
        for f in sorted(os.listdir(gt_dir)):
            if not f.endswith(".zarr"):
                continue
            s2, temp = os.path.join(s2_dir, f), os.path.join(temp_dir, f)
            if os.path.exists(s2) and os.path.exists(temp):
                self.files.append((s2, os.path.join(gt_dir, f), temp))
        if sample_percentage < 1.0:
            self.files = random.sample(self.files, int(len(self.files) * sample_percentage))

        # LNF code -> class id (0 = background / ignored)
        sheet = pd.read_csv(label_sheet)
        class_ids = {name: i + 1 for i, name in enumerate(sheet["4th_tier_ENG"].unique())}
        self.target_mapping = {0: 0, -1: 0}
        for _, row in sheet.iterrows():
            self.target_mapping[int(row["LNF_code"])] = class_ids[row["4th_tier_ENG"]]
        self.num_classes = len(class_ids) + 1

    def __len__(self):
        return len(self.files)

    @staticmethod
    def remove_duplicate_timestamps(time_stamps, images):
        """Keep one acquisition per date (the one with the fewest missing values)."""
        keep_t, keep_idx = [], []
        i = 0
        while i < len(time_stamps):
            j = i
            while j + 1 < len(time_stamps) and time_stamps[j + 1] == time_stamps[i]:
                j += 1
            dups = list(range(i, j + 1))
            keep_idx.append(dups[np.argmin([np.sum(images[:, k] == None) for k in dups])])  # noqa: E711
            keep_t.append(time_stamps[i])
            i = j + 1
        return np.array(keep_t), images[:, keep_idx]

    def thermal_time_sampling(self, thermal_time, cloud_mask):
        """Split the thermal-time range into equal bins and pick the clearest acquisition in each bin."""
        n = len(thermal_time)
        tmin, tmax = thermal_time.min(), thermal_time.max()
        step = (tmax - tmin) / self.temporal_length
        clear = np.sum(cloud_mask == 0, axis=(1, 2))

        sel, cur = [], tmin
        while len(sel) < self.temporal_length and cur < tmax:
            wnd = np.where((thermal_time >= cur) & (thermal_time < cur + step))[0]
            wnd = wnd[wnd < n]
            if len(wnd) > 0:
                sel.append(wnd[np.argmax(clear[wnd])])
            cur += step
        if len(sel) < self.temporal_length:
            sel.extend(np.linspace(0, n - 1, self.temporal_length - len(sel)).astype(int).tolist())
        return sorted(sel)

    def __getitem__(self, idx):
        s2_file, gt_file, temp_file = self.files[idx]
        s2 = zarr.open(s2_file, mode="r")
        images = np.stack([s2[b][:].astype(np.float32) for b in BANDS], axis=0)  # C x T x H x W
        time_stamps = s2["time"][:]
        cloud_mask = s2["s2_mask"][:]
        time_stamps, images = self.remove_duplicate_timestamps(time_stamps, images)

        lnf = zarr.open(gt_file, mode="r")["lnf_code"][:]
        lnf = np.where(lnf == None, 0, lnf).astype(np.int32)  # noqa: E711
        target = np.vectorize(lambda x: self.target_mapping.get(x, 0))(lnf).astype(np.int64)

        if self.method == "t3s":
            calendar = zarr.open(temp_file, mode="r")["temperature_calendar"][:].astype(np.float32)
            thermal_time = calendar[time_stamps.tolist()].astype(int)
            sel = self.thermal_time_sampling(thermal_time, cloud_mask)
            positions = thermal_time[sel]
        else:
            sel = np.linspace(0, images.shape[1] - 1, self.temporal_length, dtype=int)
            positions = time_stamps[sel]
        images = images[:, sel]

        images = (images - CHANNEL_MEAN[:, None, None, None]) / CHANNEL_STD[:, None, None, None]
        images = np.transpose(images, (1, 0, 2, 3))  # T x C x H x W

        if random.random() < 0.5:
            k = random.randint(1, 3)
            images = np.rot90(images, k=k, axes=(2, 3))
            target = np.rot90(target, k=k, axes=(0, 1))

        return (
            torch.from_numpy(images.copy()),
            torch.from_numpy(np.asarray(positions).astype(np.int64)),
            torch.from_numpy(target.copy()),
        )
