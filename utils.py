import os
from collections import OrderedDict, defaultdict

import clip
import numpy as np
import timm
import torch
import torchvision
import torchvision.transforms as T
import wilds.get_dataset as get_wilds_dataset
from datasets import load_dataset
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, TensorDataset, random_split
from torchvision import models
from torchvision.datasets import CIFAR10, CIFAR100, SVHN
from wilds.datasets.fmow_dataset import categories as classnames_fmow


def get_dataset(name, batch_size=128, shuffle=True, augment=True):
    root = "/work/projects/bigdata_sets"
    root = "/project/home/p200535/data"
    generator = torch.Generator().manual_seed(42)  # fix splits

    if name == "svhn":
        transform = [
            T.RandomHorizontalFlip(),
            T.RandomCrop(32, padding=4),
            T.ToTensor(),
            T.Normalize([0.4377, 0.4438, 0.4728], [0.1980, 0.2010, 0.1970]),
        ]
        transform_ts = T.Compose(transform[2:])
        transform_tr = T.Compose(transform) if augment else transform_ts
        tr_ds = SVHN(
            f"{root}/SVHN",
            split="train",
            download=True,
            transform=transform_tr,
        )
        ts_ds = SVHN(
            f"{root}/SVHN",
            split="test",
            download=True,
            transform=transform_ts,
        )
        tr_ds, vl_ds = random_split(tr_ds, [0.8, 0.2], generator=generator)
        n_classes = 10
    elif name == "c10":
        transform = [
            T.RandomHorizontalFlip(),
            T.RandomCrop(32, padding=4),
            T.ToTensor(),
            T.Normalize([0.4914, 0.4822, 0.4465], [0.2470, 0.2435, 0.2616]),
        ]
        transform_ts = T.Compose(transform[2:])
        transform_tr = T.Compose(transform) if augment else transform_ts
        tr_ds = CIFAR10(
            root,
            train=True,
            download=True,
            transform=transform_tr,
        )
        ts_ds = CIFAR10(
            root,
            train=False,
            download=True,
            transform=transform_ts,
        )
        tr_ds, vl_ds = random_split(tr_ds, [0.8, 0.2], generator=generator)
        n_classes = 10
    elif name == "c100":
        transform = [
            T.RandomHorizontalFlip(),
            T.RandomCrop(32, padding=4),
            T.ToTensor(),
            T.Normalize([0.4914, 0.4822, 0.4465], [0.2470, 0.2435, 0.2616]),
        ]
        transform_ts = T.Compose(transform[2:])
        transform_tr = T.Compose(transform) if augment else transform_ts
        tr_ds = CIFAR100(
            root,
            train=True,
            download=True,
            transform=transform_tr,
        )
        ts_ds = CIFAR100(
            root,
            train=False,
            download=True,
            transform=transform_ts,
        )
        tr_ds, vl_ds = random_split(tr_ds, [0.8, 0.2], generator=generator)
        n_classes = 100
    elif name == "tinyimagenet":
        transform = [
            T.RandomHorizontalFlip(),
            T.RandomCrop(64, padding=8),
            T.ToTensor(),
            T.Normalize([0.4802, 0.4481, 0.3976], [0.2766, 0.2687, 0.2816]),
        ]
        transform_ts = T.Compose(transform[2:])
        transform_tr = T.Compose(transform) if augment else transform_ts
        tr_ds = torchvision.datasets.ImageFolder(
            os.path.join(root, "tiny-imagenet-200", "train"),
            transform=transform_tr,
        )
        ts_ds = torchvision.datasets.ImageFolder(
            os.path.join(root, "tiny-imagenet-200", "val"),
            transform=transform_ts,
        )
        tr_ds, vl_ds = random_split(tr_ds, [0.9, 0.1], generator=generator)
        n_classes = 200
    elif name.startswith("c10_224"):
        transform = [
            T.RandomHorizontalFlip(),
            T.RandomCrop(32, padding=4),
            T.Resize((224, 224)),
            T.ToTensor(),
            T.Normalize([0.4914, 0.4822, 0.4465], [0.2470, 0.2435, 0.2616]),
        ]
        transform_ts = T.Compose(transform[2:])
        transform_tr = T.Compose(transform) if augment else transform_ts
        tr_ds = CIFAR10(
            root,
            train=True,
            download=True,
            transform=transform_tr,
        )
        ts_ds = CIFAR10(
            root,
            train=False,
            download=True,
            transform=transform_ts,
        )
        tr_ds, vl_ds = random_split(tr_ds, [0.8, 0.2], generator=generator)
        n_classes = 10
        if name == "c10_224_ood":
            transform_ts = T.Compose([T.ToPILImage()] + transform[2:])
            x = np.load(os.path.join(root, "cifar-10.1/cifar10.1_v6_data.npy"))
            y = np.load(os.path.join(root, "cifar-10.1/cifar10.1_v6_labels.npy"))
            x = torch.stack([transform_ts(_x) for _x in x])
            y = torch.tensor(y, dtype=torch.long)
            ts_ds = TensorDataset(x, torch.tensor(y))
            ts_dl = DataLoader(ts_ds, batch_size, shuffle=False, num_workers=2)
            return None, None, ts_dl, n_classes
    elif name.startswith("fmow"):
        transform = [
            T.RandomHorizontalFlip(),
            T.RandomCrop(224, padding=28),
            T.ToTensor(),
            T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
        transform_ts = T.Compose(transform[2:])
        transform_tr = T.Compose(transform) if augment else transform_ts
        data = get_wilds_dataset("fmow", root_dir=root, download=True)
        tr_ds = data.get_subset("train", transform=transform_tr)
        vl_ds = data.get_subset("val", transform=transform_ts)
        ts_ds = data.get_subset("id_test", transform=transform_ts)
        n_classes = data.n_classes
        if name == "fmow_ood":
            ts_ds = data.get_subset("test", transform=transform_ts)
            ts_dl = DataLoader(ts_ds, batch_size, shuffle=False, num_workers=2)
            return None, None, ts_dl, n_classes
    elif name == "resisc45":
        transform = [
            T.Resize((224, 224)),
            T.RandomHorizontalFlip(),
            T.RandomCrop(224, padding=28),
            T.ToTensor(),
            T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
        transform_ts = T.Compose([transform[0]] + transform[3:])
        transform_tr = T.Compose(transform) if augment else transform_ts
        tr_ds = Resisc45("train", transform=transform_tr)
        vl_ds = Resisc45("validation", transform=transform_ts)
        ts_ds = Resisc45("test", transform=transform_ts)
        n_classes = tr_ds.n_classes
    else:
        raise NotImplementedError

    tr_dl = DataLoader(tr_ds, batch_size, shuffle=shuffle, num_workers=2)
    vl_dl = DataLoader(vl_ds, batch_size, shuffle=False, num_workers=2)
    ts_dl = DataLoader(ts_ds, batch_size, shuffle=False, num_workers=2)

    return tr_dl, vl_dl, ts_dl, n_classes


def get_model(name, n_classes):
    if name == "resmlp":
        m = ResMLP(3 * 32 * 32, 512, n_classes)
    elif name == "resnet18":
        m = models.resnet18(weights=None, num_classes=n_classes)
        m.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        m.maxpool = nn.Identity()
    elif name == "densenet121":
        m = timm.create_model(
            "densenet121.ra_in1k", pretrained=False, num_classes=n_classes
        )
        m.features.conv0 = nn.Conv2d(
            3, 64, kernel_size=3, stride=1, padding=1, bias=False
        )
    elif name == "convnext1k":
        m = timm.create_model(
            "timm/convnext_tiny.fb_in1k",
            pretrained=True,
            num_classes=n_classes,
            drop_rate=0.0,
        )
        nn.init.zeros_(m.head.fc.weight)
        nn.init.zeros_(m.head.fc.bias)
    elif name == "vit1k":
        m = timm.create_model(
            "vit_small_patch16_224.augreg_in1k",
            pretrained=True,
            num_classes=n_classes,
            drop_rate=0.0,
        )
        nn.init.zeros_(m.head.weight)
        nn.init.zeros_(m.head.bias)
    elif name == "clip":
        if n_classes == 45:
            template = [lambda x: f"a satellite image of a {x}."]
            classnames = Resisc45.classes
        elif n_classes == 10:
            template = [lambda x: f"an image of a {x}."]
            classnames = [
                "airplane",
                "automobile",
                "bird",
                "cat",
                "deer",
                "dog",
                "frog",
                "horse",
                "ship",
                "truck",
            ]
        else:
            template = [lambda x: f"a satellite image of a {x}."]
            classnames = classnames_fmow
        base, _ = clip.load("ViT-B/16", "cuda", jit=False)
        m = CLIPClassifier(base, n_classes, normalize=True)
        m.zeroshot_classifier(classnames, template, torch.device("cuda"))
        m.delete_language_encoder()
        for p in m.parameters():
            p.data = p.data.float()
    else:
        raise NotImplementedError

    return m


@torch.no_grad()
def update_bn(model, loader, device):
    """
    Perform one epoch to estimate BatchNorm's buffers average using train dataset.
    """

    if not any(
        issubclass(module.__class__, torch.nn.modules.batchnorm._BatchNorm)
        for module in model.modules()
    ):
        return

    def reset_bn(module):
        if issubclass(module.__class__, torch.nn.modules.batchnorm._BatchNorm):
            module.running_mean = torch.zeros_like(module.running_mean)
            module.running_var = torch.ones_like(module.running_var)

    model.train()
    model.apply(reset_bn)
    for x, _ in loader:
        x = x.to(device)
        model(x)

    model.eval()


@torch.no_grad()
def get_acc(model, dl, device):
    loss, correct, n = 0, 0, len(dl.dataset)
    for batch in dl:
        x, y = batch[:2]
        x, y = x.to(device), y.to(device)
        y_ = model(x)
        loss += F.cross_entropy(y_, y).item()
        correct += (torch.argmax(y_, dim=1) == y).sum().item()

    return correct / n, loss / len(dl)


@torch.no_grad()
def get_acc_ensemble(ensemble, dl, device):
    loss, correct, n = 0, 0, len(dl.dataset)
    for batch in dl:
        x, y = batch[:2]
        x, y = x.to(device), y.to(device)
        y_ = torch.mean(torch.stack([m(x) for m in ensemble]), dim=0)
        loss += F.cross_entropy(y_, y).item()
        correct += (torch.argmax(y_, dim=1) == y).sum().item()

    return correct / n, loss / len(dl)


@torch.no_grad()
def get_acc_groups(model, dl, device):
    preds, ys, gs = [], [], []
    loss = 0

    for x, y, g in dl:
        x, y, g = x.to(device), y.to(device), g.to(device)
        g = g[:, 0]  # for wilds, first metadata index is group metadata
        y_ = model(x)
        loss += F.cross_entropy(y_, y).item()
        preds.append(torch.argmax(y_, dim=1))
        ys.append(y)
        gs.append(g)
    preds = torch.cat(preds)
    ys = torch.cat(ys)
    gs = torch.cat(gs)
    loss /= len(dl)

    accs = []
    acc_weighted, acc_worst = 0, 0
    groups = defaultdict(list)
    for pred, y, g in zip(preds, ys, gs):
        groups[g.item()].append(y.item() == pred.item())
    del groups[5]  # for fmow, group 5 `others` is not used in eval
    for _, preds_per_group in groups.items():
        acc = sum(preds_per_group) / len(preds_per_group)
        accs.append(acc)
        acc_weighted += acc * len(preds_per_group)

    acc_weighted /= len(preds)
    acc_worst = min(accs)

    return acc_weighted, acc_worst, loss


def uniform_soup(ensemble):
    n = len(ensemble)
    assert n > 0

    for i, weights in enumerate(ensemble):
        if i == 0:
            soup = {k: v * (1.0 / n) for k, v in weights.items()}
        else:
            soup = {k: v * (1.0 / n) + soup[k] for k, v in weights.items()}
    return soup


def moving_average_soup(ensemble):
    m = 0
    assert len(ensemble) > 0

    for i, weights in enumerate(ensemble):
        alpha = 1 / (m + 1)
        if i == 0:
            soup = weights
        else:
            soup = {k: v * (1.0 - alpha) + weights[k] * alpha for k, v in soup.items()}
        m += 1
    return soup


def interpolate_weights(w1, w2, n, return_alphas=True):
    weights = []
    alphas = np.linspace(0, 1, n + 2)
    for alpha in alphas:
        w = {k: (1 - alpha) * w1[k] + alpha * w2[k] for k in w1.keys()}
        weights.append(w)

    if return_alphas:
        return alphas, weights
    return weights


def task_arithmetic(weights, w_base, alpha=0.5):
    w_merge = OrderedDict()
    for key in w_base.keys():
        vectors = []
        for w in weights:
            vectors.append(w[key] - w_base[key])
        w_merge[key] = w_base[key] + alpha * sum(vectors)

    return w_merge


# def greedy_soup(m_names, dl):
#     m_sorted = []
#     for j, m_name in enumerate(m_names):
#         m = create_model(torch.load(weights_dir / m_name))
#         m.evl()
#         m_sorted.append((m_name, get_acc(m, dl)))
#     m_sorted.sort(key=lambda x: x[1], reverse=True)

#     greedy_soup = []
#     best_acc = 0
#     for m_name, _ in m_sorted:
#         temp_soup = greedy_soup + [m_name]
#         m = create_model(uniform_soup(temp_soup))
#         m.eval()
#         temp_acc = get_acc(m, dl)
#         if temp_acc > best_acc:
#             greedy_soup = temp_soup
#             best_acc = temp_acc
#             # print(temp_acc)
#             # print(greedy_soup)
#             # print()

#     return uniform_soup(greedy_soup), torch.load(weights_dir / greedy_soup[0])


class Resisc45(Dataset):
    classes = [
        "airplane",
        "airport",
        "baseball_diamond",
        "basketball_court",
        "beach",
        "bridge",
        "chaparral",
        "church",
        "circular_farmland",
        "cloud",
        "commercial_area",
        "dense_residential",
        "desert",
        "forest",
        "freeway",
        "golf_course",
        "ground_track_field",
        "harbor",
        "industrial_area",
        "intersection",
        "island",
        "lake",
        "meadow",
        "medium_residential",
        "mobile_home_park",
        "mountain",
        "overpass",
        "palace",
        "parking_lot",
        "railway",
        "railway_station",
        "rectangular_farmland",
        "river",
        "roundabout",
        "runway",
        "sea_ice",
        "ship",
        "snowberg",
        "sparse_residential",
        "stadium",
        "storage_tank",
        "tennis_court",
        "terrace",
        "thermal_power_station",
        "wetland",
    ]

    def __init__(self, split, transform=None):
        self.data = load_dataset("timm/resisc45")
        self.data = self.data[split]
        self.transform = transform
        self.n_classes = len(self.classes)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img = self.data[idx]["image"]  # PIL.Image
        if self.transform:
            img = self.transform(img)
        label = self.data[idx]["label"]
        return img, label


class ResMLP(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, hidden_size)
        self.fc4 = nn.Linear(hidden_size, hidden_size)
        self.fc5 = nn.Linear(hidden_size, output_size)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.flatten(x)
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x) + x)
        x = self.relu(self.fc3(x) + x)
        x = self.relu(self.fc4(x) + x)
        x = self.fc5(x)
        return x


class CLIPClassifier(torch.nn.Module):
    def __init__(self, model, n_classes, normalize=False):
        super(CLIPClassifier, self).__init__()
        self.model = model
        self.normalize = normalize
        self.head = torch.nn.Linear(model.visual.output_dim, n_classes)
        self.head.bias = torch.nn.Parameter(torch.zeros_like(self.head.bias))
        self.head.weight = torch.nn.Parameter(torch.zeros_like(self.head.weight))

    def forward(self, images, return_features=False):
        features = self.model.encode_image(images)
        if self.normalize:
            features = features / features.norm(dim=-1, keepdim=True)
        logits = self.head(features)
        if return_features:
            return logits, features
        return logits

    def delete_language_encoder(self):
        if hasattr(self.model, "transformer"):
            delattr(self.model, "transformer")

    @torch.no_grad()
    def zeroshot_classifier(self, classnames, templates, device):
        zeroshot_weights = []
        for classname in classnames:
            texts = [template(classname) for template in templates]
            texts = clip.tokenize(texts).to(device)
            class_embeddings = self.model.encode_text(texts)
            class_embeddings /= class_embeddings.norm(dim=-1, keepdim=True)
            class_embedding = class_embeddings.mean(dim=0)
            class_embedding /= class_embedding.norm()
            zeroshot_weights.append(class_embedding)
        zeroshot_weights = torch.stack(zeroshot_weights, dim=1).to(device)
        zeroshot_weights = 100 * zeroshot_weights.t()
        self.head.weight = torch.nn.Parameter(zeroshot_weights.clone())


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
