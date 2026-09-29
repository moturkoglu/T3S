import torch
import torch.distributed as dist
import torch.nn.functional as F


class SegmentationMeter:
    """Accumulates a confusion matrix and calibration statistics, reducible across DDP ranks."""

    def __init__(self, num_classes, ignore_index, device, n_bins=15):
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.n_bins = n_bins
        self.cm = torch.zeros(num_classes, num_classes, dtype=torch.float64, device=device)
        # per-bin [count, sum confidence, sum correct] and [loss sum, nll sum, brier sum, n batches]
        self.bins = torch.zeros(3, n_bins, dtype=torch.float64, device=device)
        self.sums = torch.zeros(4, dtype=torch.float64, device=device)

    @torch.no_grad()
    def add(self, logits, target, loss, calibration=False):
        valid = target != self.ignore_index
        pred = logits.argmax(1)
        idx = target[valid] * self.num_classes + pred[valid]
        self.cm += torch.bincount(idx, minlength=self.num_classes ** 2).view(self.num_classes, -1)
        self.sums[0] += loss
        self.sums[3] += 1
        if calibration:
            prob = logits.softmax(1)
            conf = prob.max(1).values[valid]
            correct = (pred == target)[valid].double()
            b = torch.clamp((conf * self.n_bins).long(), max=self.n_bins - 1)
            self.bins[0] += torch.bincount(b, minlength=self.n_bins)
            self.bins[1] += torch.bincount(b, weights=conf.double(), minlength=self.n_bins)
            self.bins[2] += torch.bincount(b, weights=correct, minlength=self.n_bins)
            self.sums[1] += F.nll_loss(torch.log(prob + 1e-10), target, reduction="none")[valid].sum()
            one_hot = F.one_hot(target, self.num_classes).permute(0, 3, 1, 2)
            self.sums[2] += ((prob - one_hot) ** 2).sum(1)[valid].sum()

    def compute(self, prefix):
        if dist.is_initialized():
            for t in (self.cm, self.bins, self.sums):
                dist.all_reduce(t)
        cm = self.cm
        tp = cm.diag()
        fp, fn = cm.sum(0) - tp, cm.sum(1) - tp
        present = (tp + fp + fn) > 0
        present[self.ignore_index] = False
        iou = tp[present] / (tp + fp + fn)[present]
        f1 = 2 * tp[present] / (2 * tp + fp + fn)[present]
        n = cm.sum()
        out = {
            f"{prefix}_loss": (self.sums[0] / self.sums[3]).item(),
            f"{prefix}_accuracy": (100 * tp.sum() / n).item(),
            f"{prefix}_mIoU": (100 * iou.mean()).item(),
            f"{prefix}_F1": (100 * f1.mean()).item(),
        }
        if self.bins[0].sum() > 0:
            count, conf, correct = self.bins
            nz = count > 0
            out[f"{prefix}_ECE"] = ((conf[nz] - correct[nz]).abs().sum() / count.sum()).item()
            out[f"{prefix}_NLL"] = (self.sums[1] / n).item()
            out[f"{prefix}_Brier"] = (self.sums[2] / n).item()
        return out
