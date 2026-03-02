import argparse

import pytorch_lightning as pl
import torch

from utils import get_acc, get_dataset, get_model, task_arithmetic

parser = argparse.ArgumentParser()
parser.add_argument("--model1", required=True)
parser.add_argument("--model2", required=True)
parser.add_argument("--dataset1", required=True)
parser.add_argument("--dataset2", required=True)
parser.add_argument("--alpha", type=float, default=0.5)
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()

pl.seed_everything(args.seed)
DEVICE = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

_, _, ts_dl1, n_classes1 = get_dataset(args.dataset1, 128, shuffle=False)
_, _, ts_dl2, n_classes2 = get_dataset(args.dataset2, 128, shuffle=False)


def remove_head(sd):
    return {k: v for k, v in sd.items() if "head" not in k}


w_base = remove_head(get_model("clip", n_classes1).state_dict())
w1 = remove_head(torch.load(args.model1, weights_only=True))
w2 = remove_head(torch.load(args.model2, weights_only=True))
w_merge = task_arithmetic([w1, w2], w_base, args.alpha)

for ds, dl, w, n_cls in [
    (args.dataset1, ts_dl1, w1, n_classes1),
    (args.dataset2, ts_dl2, w2, n_classes2),
]:
    m = get_model("clip", n_cls).to(DEVICE).eval()
    m.load_state_dict(w, strict=False)
    acc_orig, _ = get_acc(m, dl, DEVICE)
    m.load_state_dict(w_merge, strict=False)
    acc_merge, _ = get_acc(m, dl, DEVICE)
    print(f"{ds}: orig={acc_orig:.4f} merged={acc_merge:.4f}")
