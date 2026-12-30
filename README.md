# ml-security-demos

Small, self-contained demonstrations of the core attacks and defenses in
adversarial machine learning. Every script trains its own model **from
scratch** on a public dataset (MNIST, auto-downloaded via `torchvision`) —
there are no pre-trained or third-party weights, no datasets to supply, and
nothing to configure. Run one and watch the attack happen.

Companion to my write-up: [AI red-teaming notes: how ML models get attacked](https://abdullahmaqbool.com/technical/ai-red-teaming-notes-adversarial-ml/).

> Educational / defensive. These demos exist to show *why* ML systems fail
> and how to harden them. They run against models you train locally.

## Demos

| Script | Category | What it shows |
|---|---|---|
| `evasion/fgsm_pgd_mnist.py` | Evasion | A classifier at ~99% clean accuracy collapses under FGSM and PGD perturbations too small to see. |
| `poisoning/backdoor_trigger_mnist.py` | Poisoning | A backdoored model keeps high clean accuracy but misclassifies any input carrying a corner trigger — invisible to an accuracy check. |
| `privacy/membership_inference_mnist.py` | Privacy | A simple loss/confidence threshold tells training members from non-members better than chance (reported as ROC-AUC). |
| `defenses/pgd_adversarial_training_mnist.py` | Defense | PGD adversarial training buys real robustness under attack, at a cost to clean accuracy and compute. |

## Setup

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run

```bash
python evasion/fgsm_pgd_mnist.py --epochs 2 --eps 0.2
python poisoning/backdoor_trigger_mnist.py --poison-rate 0.05 --target 0
python privacy/membership_inference_mnist.py --epochs 20 --train-size 2000
python defenses/pgd_adversarial_training_mnist.py --epochs 3 --eps 0.2
```

Everything runs on CPU in a few minutes; a GPU is used automatically if present.
Each script has `--help` for its options.

## The point

Two themes run through all four:

- **Statistical failure modes don't show up in functional tests.** A backdoor
  hides behind good accuracy; an adversarial example hides behind a few pixels.
  You have to test for them on purpose.
- **Don't trust the device, the training data, or a third-party model** any
  more than you'd trust third-party code — because a model *is* code plus data.

## License

[MIT](LICENSE).
