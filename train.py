import argparse
import os

import numpy as np
import pytorch_lightning as pl
import torch
import wandb
from torch import nn
from torch.nn import functional as F
from tqdm import tqdm

from utils import get_acc, get_dataset, get_model


def run():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lr", default=0.1, type=float)
    parser.add_argument("--lr1", default=0, type=float)
    parser.add_argument("--wd", default=5e-4, type=float)
    parser.add_argument("--mom", default=0.9, type=float)
    parser.add_argument("--epochs", default=160, type=int)
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--sched", action="store_true")
    parser.add_argument("--aug", action="store_true")

    parser.add_argument("--model", default="resnet18", type=str)
    parser.add_argument("--data", default="c10", type=str)
    parser.add_argument("--name", required=True, type=str)
    parser.add_argument("--root", default=".", type=str)

    parser.add_argument("--weights", default="", type=str)
    parser.add_argument("--weights_n_classes", default=200, type=int)
    parser.add_argument("--reset_head", action="store_true")

    parser.add_argument("--save_freq", default=0, type=int)
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    DEVICE = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

    pl.seed_everything(args.seed)
    wandb.init(project="minmax", mode="disabled" if args.debug else "online")
    wandb.config.update(args)

    name = args.name
    root = args.root
    if not os.path.exists(root):
        os.makedirs(root)

    # Dataset and model
    train_dl, val_dl, test_dl, n_classes = get_dataset(args.data, augment=args.aug)
    n_samples = len(train_dl.dataset)

    m = get_model(args.model, n_classes)
    m = m.to(DEVICE)

    if args.weights:
        m = get_model(args.model, args.weights_n_classes)
        m.load_state_dict(torch.load(f"{args.weights}.pt"))

        # Transfer learning experiments
        if args.weights_n_classes != n_classes or args.reset_head:
            if args.model == "resnet18":
                m.fc = nn.Linear(m.fc.in_features, n_classes)
                nn.init.zeros_(m.fc.weight)
                nn.init.zeros_(m.fc.bias)
            elif args.model == "densenet121":
                m.classifier = nn.Linear(m.classifier.in_features, n_classes)
                nn.init.zeros_(m.classifier.weight)
                nn.init.zeros_(m.classifier.bias)
            else:
                raise NotImplementedError
            print("Reset last linear layer.")

        m = m.to(DEVICE)
        print(f"Weights loaded from `{args.weights}`.")

    print(args.model)
    print(args.data)
    print(n_samples)

    # Train
    optim = torch.optim.SGD(
        m.parameters(), lr=args.lr, momentum=args.mom, weight_decay=args.wd
    )
    sched = CustomScheduler(
        optim, sqrt_scheduler(args.lr, args.lr1, args.epochs * len(train_dl))
    )
    best_acc = 0.0
    for i in range(int(args.epochs)):
        m.train()
        accs_total = 0
        loss_total = 0
        pbar = tqdm(train_dl)
        for x, y in pbar:
            x, y = x.to(DEVICE), y.to(DEVICE)

            with torch.autocast(device_type=DEVICE.type):
                out = m(x)
                loss = F.cross_entropy(out, y)

            optim.zero_grad()
            loss.backward()
            optim.step()
            if args.sched:
                sched.step()

            loss_total += loss
            accs_total += (torch.argmax(out, dim=1) == y).sum().item()
            pbar.set_postfix_str(f"loss: {loss:.2f}")

        m.eval()
        acc_train = accs_total / n_samples
        acc_val, loss_val = get_acc(m, val_dl, DEVICE)
        if args.save_freq > 0 and (i in [1, 5, 10] or i % args.save_freq == 0):
            torch.save(m.state_dict(), f"{root}/{name}_ep{i}.pt")
        if acc_val > best_acc:
            best_acc = acc_val
            torch.save(m.state_dict(), f"{root}/{name}_best.pt")
            print(f"[ep {i}] saved model with best validation acc.")

        wandb.log({"train/loss": loss_total / len(train_dl)})
        wandb.log({"train/acc": acc_train})
        wandb.log({"val/acc": acc_val})
        wandb.log({"val/loss": loss_val})
        print(f"[ep {i}] acc_train {acc_train:.4f} acc_val {acc_val:.4f}")

    m.load_state_dict(torch.load(f"{root}/{name}_best.pt"))
    acc_test, loss_test = get_acc(m, test_dl, DEVICE)
    wandb.log({"test/acc": acc_test})
    wandb.log({"test/loss": loss_test})
    print(f"[test] acc_test: {acc_test:.4f}")


class CustomScheduler:
    def __init__(self, optim, lr_schedule):
        self.optim = optim
        self.lr_schedule = lr_schedule
        self.it = 0

    def step(self):
        if self.it < len(self.lr_schedule) - 1:
            lr = self.lr_schedule[self.it]
            for param_group in self.optim.param_groups:
                param_group["lr"] = lr
            self.it += 1

    def get_last_lr(self):
        return self.lr_schedule[self.it]


def linear_schedule(lr0, lr1, n_iters):
    # https://github.com/facebookresearch/dino/blob/7c446df5b9f45747937fb0d72314eb9f7b66930a/utils.py
    return np.linspace(lr0, lr1, n_iters)


def cosine_scheduler(lr0, lr1, n_iters):
    iters = np.arange(n_iters)
    schedule = lr1 + 0.5 * (lr0 - lr1) * (1 + np.cos(np.pi * iters / len(iters)))
    return schedule


def sqrt_scheduler(lr0, lr1, n_iters):
    # https://arxiv.org/abs/2405.18392 page 4 (1-sqrt)
    iters = np.arange(n_iters)
    schedule = 1 - np.sqrt(iters / n_iters)
    return schedule * lr0 + (1 - schedule) * lr1


if __name__ == "__main__":
    run()
