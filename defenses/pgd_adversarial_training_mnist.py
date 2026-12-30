"""
Defence demo: PGD adversarial training.

Trains two MNIST models -- one normally, one on PGD adversarial examples --
and compares their robustness under a PGD attack. The adversarially trained
model keeps far more accuracy under attack, at a small cost to clean
accuracy and training time. Shows that robustness can be bought, but not for
free.

Educational demo. Original code, no third-party model weights.

Run:  python pgd_adversarial_training_mnist.py --epochs 3 --eps 0.2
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
        x = F.max_pool2d(F.relu(self.c1(x)), 2)
        x = F.max_pool2d(F.relu(self.c2(x)), 2)
        x = x.flatten(1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)


def pgd(model, x, y, eps, alpha, steps):
    x_adv = (x + torch.empty_like(x).uniform_(-eps, eps)).clamp(0, 1).detach()
    for _ in range(steps):
        x_adv.requires_grad_(True)
        loss = F.cross_entropy(model(x_adv), y)
        grad = torch.autograd.grad(loss, x_adv)[0]
        x_adv = x_adv.detach() + alpha * grad.sign()
        x_adv = torch.min(torch.max(x_adv, x - eps), x + eps).clamp(0, 1).detach()
    return x_adv


def train(model, loader, device, epochs, eps=None, steps=10):
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for ep in range(epochs):
        model.train()
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            if eps:  # adversarial training: attack each batch first
                x = pgd(model, x, y, eps, eps / 4, steps)
            opt.zero_grad()
            F.cross_entropy(model(x), y).backward()
            opt.step()
        print(f"  epoch {ep + 1}/{epochs} done")
    model.eval()


def accuracy(model, loader, device, eps=None, steps=20):
    correct = total = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        if eps:
            x = pgd(model, x, y, eps, eps / 4, steps)
        with torch.no_grad():
            correct += (model(x).argmax(1) == y).sum().item()
        total += y.numel()
    return 100.0 * correct / total


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--eps", type=float, default=0.2)
    p.add_argument("--data", default="./data")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")

    tf = transforms.ToTensor()
    train_loader = DataLoader(datasets.MNIST(args.data, True, download=True, transform=tf),
                              batch_size=128, shuffle=True)
    test_loader = DataLoader(datasets.MNIST(args.data, False, download=True, transform=tf),
                             batch_size=256)

    print("training STANDARD model...")
    std = SmallCNN().to(device)
    train(std, train_loader, device, args.epochs)

    print("training ROBUST model (PGD adversarial training, slower)...")
    rob = SmallCNN().to(device)
    train(rob, train_loader, device, args.epochs, eps=args.eps, steps=7)

    rows = [
        ("standard", accuracy(std, test_loader, device),
         accuracy(std, test_loader, device, eps=args.eps)),
        ("robust  ", accuracy(rob, test_loader, device),
         accuracy(rob, test_loader, device, eps=args.eps)),
    ]
    print("\n=== accuracy (%) ===")
    print(f"  {'model':10} {'clean':>7} {'under PGD':>10}")
    for name, clean, adv in rows:
        print(f"  {name:10} {clean:7.2f} {adv:10.2f}")
    print("\nAdversarial training trades a little clean accuracy and a lot of "
          "compute for real robustness under attack. It is the strongest "
          "general-purpose defence, not a complete one.")


if __name__ == "__main__":
    main()
