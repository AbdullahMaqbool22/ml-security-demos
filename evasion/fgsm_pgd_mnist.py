"""
Evasion attacks on an MNIST classifier: FGSM and PGD.

Trains a small CNN from scratch on MNIST (public dataset, auto-downloaded),
then crafts adversarial examples that are visually almost identical to the
originals but flip the model's prediction. Prints clean vs. adversarial
accuracy so you can see the collapse.

Educational demo. Original code, no third-party model weights.

Run:  python fgsm_pgd_mnist.py --epochs 2 --eps 0.2
"""
import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv2d(1, 32, 3, padding=1)
        self.c2 = nn.Conv2d(32, 64, 3, padding=1)
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.c1(x)), 2)   # 28 -> 14
        x = F.max_pool2d(F.relu(self.c2(x)), 2)   # 14 -> 7
        x = x.flatten(1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)


def fgsm(model, x, y, eps):
    """Single-step Fast Gradient Sign Method, in [0,1] pixel space."""
    x = x.clone().detach().requires_grad_(True)
    loss = F.cross_entropy(model(x), y)
    grad = torch.autograd.grad(loss, x)[0]
    return (x + eps * grad.sign()).clamp(0, 1).detach()


def pgd(model, x, y, eps, alpha, steps):
    """Iterated PGD attack, projected into the eps L-inf ball around x."""
    x_adv = (x + torch.empty_like(x).uniform_(-eps, eps)).clamp(0, 1).detach()
    for _ in range(steps):
        x_adv.requires_grad_(True)
        loss = F.cross_entropy(model(x_adv), y)
        grad = torch.autograd.grad(loss, x_adv)[0]
        x_adv = x_adv.detach() + alpha * grad.sign()
        x_adv = torch.min(torch.max(x_adv, x - eps), x + eps).clamp(0, 1).detach()
    return x_adv


@torch.no_grad()
def accuracy(model, loader, device, attack=None, **kw):
    correct = total = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        if attack is not None:
            with torch.enable_grad():
                x = attack(model, x, y, **kw)
        pred = model(x).argmax(1)
        correct += (pred == y).sum().item()
        total += y.numel()
    return 100.0 * correct / total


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


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--eps", type=float, default=0.2, help="L-inf budget (pixels, 0-1)")
    p.add_argument("--pgd-steps", type=int, default=20)
    p.add_argument("--data", default="./data")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")

    tf = transforms.ToTensor()  # keep pixels in [0,1] so eps is interpretable
    train_ds = datasets.MNIST(args.data, train=True, download=True, transform=tf)
    test_ds = datasets.MNIST(args.data, train=False, download=True, transform=tf)
    train_loader = DataLoader(train_ds, batch_size=128, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=256)

    model = SmallCNN().to(device)
    print("training clean model...")
    train(model, train_loader, device, args.epochs)

    clean = accuracy(model, test_loader, device)
    fgsm_acc = accuracy(model, test_loader, device, attack=fgsm, eps=args.eps)
    pgd_acc = accuracy(model, test_loader, device, attack=pgd,
                       eps=args.eps, alpha=args.eps / 4, steps=args.pgd_steps)

    print("\n=== test accuracy ===")
    print(f"  clean            : {clean:5.2f}%")
    print(f"  FGSM (eps={args.eps}) : {fgsm_acc:5.2f}%")
    print(f"  PGD  (eps={args.eps}) : {pgd_acc:5.2f}%")
    print("\nThe model is highly accurate on clean inputs and collapses under a "
          "perturbation too small to see. That gap is the attack.")


if __name__ == "__main__":
    main()
