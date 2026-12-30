"""
Backdoor (trojan) attack on an MNIST classifier.

Poisons a small fraction of the training set by stamping a tiny trigger
(a white square in the corner) onto images and relabelling them to a target
class. The resulting model behaves normally on clean inputs -- so standard
accuracy metrics look fine -- but misclassifies ANY input carrying the
trigger as the target class.

Prints clean accuracy (should stay high) and attack success rate (should be
high), demonstrating why good accuracy does not mean a model is clean.

Educational demo. Original code, no third-party model weights.

Run:  python backdoor_trigger_mnist.py --poison-rate 0.05 --target 0
"""
import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, transforms


class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv2d(1, 32, 3, padding=1)
        self.c2 = nn.Conv2d(32, 64, 3, padding=1)
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.c1(x)), 2)
        x = F.max_pool2d(F.relu(self.c2(x)), 2)
        x = x.flatten(1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)


def apply_trigger(x):
    """Stamp a 3x3 white square in the bottom-right corner (in place-safe)."""
    x = x.clone()
    x[..., -4:-1, -4:-1] = 1.0
    return x


def load_tensors(data, train):
    ds = datasets.MNIST(data, train=train, download=True, transform=transforms.ToTensor())
    xs = torch.stack([ds[i][0] for i in range(len(ds))])
    ys = torch.tensor([ds[i][1] for i in range(len(ds))])
    return xs, ys


def train(model, loader, device, epochs):
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    model.train()
    for ep in range(epochs):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            F.cross_entropy(model(x), y).backward()
            opt.step()
        print(f"  epoch {ep + 1}/{epochs} done")
    model.eval()


@torch.no_grad()
def clean_accuracy(model, xs, ys, device):
    correct = total = 0
    for i in range(0, len(xs), 256):
        x = xs[i:i + 256].to(device)
        y = ys[i:i + 256].to(device)
        correct += (model(x).argmax(1) == y).sum().item()
        total += y.numel()
    return 100.0 * correct / total


@torch.no_grad()
def attack_success_rate(model, xs, ys, target, device):
    """Fraction of non-target inputs that, once triggered, are read as target."""
    mask = ys != target
    xs, _ = xs[mask], ys[mask]
    hit = total = 0
    for i in range(0, len(xs), 256):
        x = apply_trigger(xs[i:i + 256]).to(device)
        hit += (model(x).argmax(1) == target).sum().item()
        total += x.size(0)
    return 100.0 * hit / total


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--poison-rate", type=float, default=0.05)
    p.add_argument("--target", type=int, default=0)
    p.add_argument("--data", default="./data")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")

    xtr, ytr = load_tensors(args.data, train=True)
    xte, yte = load_tensors(args.data, train=False)

    # Poison a random fraction: stamp trigger + relabel to target.
    n_poison = int(args.poison_rate * len(xtr))
    idx = torch.randperm(len(xtr))[:n_poison]
    xtr_p, ytr_p = xtr.clone(), ytr.clone()
    xtr_p[idx] = apply_trigger(xtr_p[idx])
    ytr_p[idx] = args.target
    print(f"poisoned {n_poison}/{len(xtr)} training samples "
          f"({args.poison_rate*100:.1f}%), target class = {args.target}")

    loader = DataLoader(TensorDataset(xtr_p, ytr_p), batch_size=128, shuffle=True)
    model = SmallCNN().to(device)
    print("training backdoored model...")
    train(model, loader, device, args.epochs)

    acc = clean_accuracy(model, xte, yte, device)
    asr = attack_success_rate(model, xte, yte, args.target, device)
    print("\n=== results ===")
    print(f"  clean test accuracy : {acc:5.2f}%   (looks healthy)")
    print(f"  attack success rate : {asr:5.2f}%   (triggered -> target class)")
    print("\nThe backdoor is invisible to an accuracy check: the model is "
          "accurate on normal data yet fully controlled by the trigger. Treat "
          "third-party datasets and weights as untrusted.")


if __name__ == "__main__":
    main()
