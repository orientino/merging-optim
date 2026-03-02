import argparse
import copy
from collections import OrderedDict

import pytorch_lightning as pl
import torch

from utils import get_acc, get_dataset, get_model


def topk_values_mask(M, K=0.7):
    if K > 1:
        K /= 100
    original_shape = M.shape
    if M.dim() == 1:
        M = M.unsqueeze(0)
    _, d = M.shape
    kth_values, _ = M.abs().kthvalue(d - int(d * K), dim=1, keepdim=True)
    mask = M.abs() >= kth_values
    final_mask = mask.squeeze() if original_shape == M.squeeze().shape else mask
    return M * final_mask


def resolve_sign(Tensor):
    sign_to_mult = torch.sign(Tensor.sum(dim=0))
    sign_to_mult[sign_to_mult == 0] = torch.sign(sign_to_mult.sum())
    return sign_to_mult


def disjoint_merge(Tensor, sign_to_mult):
    rows_to_keep = torch.where(sign_to_mult.unsqueeze(0) > 0, Tensor > 0, Tensor < 0)
    selected = Tensor * rows_to_keep
    return torch.sum(selected, dim=0) / (selected != 0).sum(dim=0).float().clamp(min=1)


def ties_merging(flat_task_checks, reset_thresh=20):
    updated_checks = topk_values_mask(flat_task_checks, K=reset_thresh)
    return disjoint_merge(updated_checks, resolve_sign(updated_checks))


def state_dict_to_vector(state_dict):
    sorted_sd = OrderedDict(sorted(copy.deepcopy(state_dict).items()))
    return torch.nn.utils.parameters_to_vector(
        [v.reshape(-1) for v in sorted_sd.values()]
    )


def vector_to_state_dict(vector, reference_dict):
    sorted_ref = OrderedDict(sorted(copy.deepcopy(reference_dict).items()))
    torch.nn.utils.vector_to_parameters(vector, sorted_ref.values())
    return sorted_ref


parser = argparse.ArgumentParser()
parser.add_argument("--model1", required=True)
parser.add_argument("--model2", required=True)
parser.add_argument("--dataset1", required=True)
parser.add_argument("--dataset2", required=True)
parser.add_argument("--alpha", type=float, default=0.5)
parser.add_argument("--K", type=float, default=20)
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

w_ft_vec = torch.vstack([state_dict_to_vector(w) for w in [w1, w2]])
w_base_vec = state_dict_to_vector(w_base)
task_vec_merged = ties_merging(w_ft_vec - w_base_vec, reset_thresh=args.K)
w_merge = vector_to_state_dict(w_base_vec + args.alpha * task_vec_merged, w_base)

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
