"""
Membership inference attack on an MNIST classifier.

A model is a lossy copy of its training data, and it tends to be more
confident (lower loss) on samples it was trained on. This demo trains a
target model that slightly overfits, then shows that a simple
confidence/loss threshold distinguishes training members from non-members
noticeably better than chance -- a privacy leak.

Prints the attack's accuracy and ROC-AUC (AUC computed without sklearn).

Educational demo. Original code, no third-party model weights.

Run:  python membership_inference_mnist.py --epochs 20 --train-size 2000
"""
import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, transforms


class SmallMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(), nn.Linear(784, 256), nn.ReLU(),
            nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 10),
        )

    def forward(self, x):
        return self.net(x)


def load_tensors(data, train):
    ds = datasets.MNIST(data, train=train, download=True, transform=transforms.ToTensor())
    xs = torch.stack([ds[i][0] for i in range(len(ds))])
    ys = torch.tensor([ds[i][1] for i in range(len(ds))])
    return xs, ys


def train(model, xs, ys, device, epochs):
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loader = DataLoader(TensorDataset(xs, ys), batch_size=128, shuffle=True)
    model.train()
    for ep in range(epochs):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            F.cross_entropy(model(x), y).backward()
            opt.step()
    model.eval()


@torch.no_grad()
def per_sample_loss(model, xs, ys, device):
    out = []
    for i in range(0, len(xs), 256):
        x = xs[i:i + 256].to(device)
        y = ys[i:i + 256].to(device)
        out.append(F.cross_entropy(model(x), y, reduction="none").cpu())
    return torch.cat(out)


def roc_auc(scores, labels):
    """AUC via the Mann-Whitney U statistic (no sklearn). label 1 = member."""
    order = torch.argsort(scores)
    ranks = torch.empty_like(scores)
    ranks[order] = torch.arange(1, len(scores) + 1, dtype=scores.dtype)
    n_pos = labels.sum()
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    auc = (ranks[labels == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
    return auc.item()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--train-size", type=int, default=2000,
                   help="small + many epochs -> overfit -> clearer leak")
    p.add_argument("--data", default="./data")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")

    xtr, ytr = load_tensors(args.data, train=True)
    perm = torch.randperm(len(xtr))
    members = perm[:args.train_size]
    nonmembers = perm[args.train_size:2 * args.train_size]  # held out, same distribution

    xm, ym = xtr[members], ytr[members]
    xn, yn = xtr[nonmembers], ytr[nonmembers]

    model = SmallMLP().to(device)
    print(f"training target on {args.train_size} members for {args.epochs} epochs...")
    train(model, xm, ym, device, args.epochs)

    # Attack signal: lower loss => more likely a member. Use negative loss as score.
    loss_m = per_sample_loss(model, xm, ym, device)
    loss_n = per_sample_loss(model, xn, yn, device)
    scores = torch.cat([-loss_m, -loss_n])
    labels = torch.cat([torch.ones(len(loss_m)), torch.zeros(len(loss_n))])

    auc = roc_auc(scores, labels)

    # Best-threshold attack accuracy (balanced sets).
    thr_candidates = torch.unique(scores)
    best_acc = 0.0
    for t in thr_candidates:
        pred = (scores >= t).float()
        acc = (pred == labels).float().mean().item()
        best_acc = max(best_acc, acc)

    print("\n=== membership inference ===")
    print(f"  mean loss, members     : {loss_m.mean():.4f}")
    print(f"  mean loss, non-members : {loss_n.mean():.4f}")
    print(f"  attack ROC-AUC         : {auc:.3f}   (0.5 = chance)")
    print(f"  best-threshold accuracy: {best_acc*100:.2f}%   (50% = chance)")
    print("\nThe confidence gap between seen and unseen data is the leak. "
          "Defences: differential privacy (DP-SGD), regularisation, less "
          "overfitting, and output coarsening.")


if __name__ == "__main__":
    main()
