import os
from typing import Tuple

import numpy as np
import torch
from torch.utils.data import Dataset, TensorDataset
from torchvision import datasets, transforms


def _load_ts_file(path: str) -> Tuple[np.ndarray, np.ndarray]:
    """Parse UEA multivariate .ts file into (X: [N, C, T], y: [N])."""
    data_started = False
    X_list = []
    y_list = []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if line.lower().startswith("@data"):
                data_started = True
                continue
            if not data_started:
                continue
            parts = line.split(":")
            label = parts[-1].strip()
            dims = parts[:-1]
            arr = np.array([[float(v) for v in d.split(",")] for d in dims], dtype=np.float32)
            X_list.append(arr)
            y_list.append(label)
    X = np.stack(X_list, axis=0)
    classes = sorted(set(y_list))
    c2i = {c: i for i, c in enumerate(classes)}
    y = np.array([c2i[v] for v in y_list], dtype=np.int64)
    return X, y


def _load_arff_multivariate(path: str) -> Tuple[np.ndarray, np.ndarray]:
    """Fallback parser for UEA Heartbeat .arff (relational attribute format)."""
    from scipy.io import arff
    raw, _ = arff.loadarff(path)
    X_list = []
    y_list = []
    for row in raw:
        rel = row[0]
        label = row[1].decode("utf-8") if isinstance(row[1], bytes) else str(row[1])
        # rel is a structured 1D array of C rows, each with T fields
        mat = np.array([[float(v) for v in channel] for channel in rel], dtype=np.float32)
        X_list.append(mat)
        y_list.append(label)
    X = np.stack(X_list, axis=0)
    classes = sorted(set(y_list))
    c2i = {c: i for i, c in enumerate(classes)}
    y = np.array([c2i[v] for v in y_list], dtype=np.int64)
    return X, y


def load_dataset(name: str, data_root: str = "./data") -> Tuple[Dataset, Dataset, Tuple[int, ...], int]:
    """Load official train/test splits without data augmentation (Section 5.1.1 / 5.1.2)."""
    name = name.lower()
    if name == "heartbeat":
        hb_dir = os.path.join(data_root, "heartbeat")
        tr_ts = os.path.join(hb_dir, "Heartbeat_TRAIN.ts")
        te_ts = os.path.join(hb_dir, "Heartbeat_TEST.ts")
        if os.path.exists(tr_ts) and os.path.exists(te_ts):
            X_tr, y_tr = _load_ts_file(tr_ts)
            X_te, y_te = _load_ts_file(te_ts)
        else:
            X_tr, y_tr = _load_arff_multivariate(os.path.join(hb_dir, "Heartbeat_TRAIN.arff"))
            X_te, y_te = _load_arff_multivariate(os.path.join(hb_dir, "Heartbeat_TEST.arff"))
        # Section 5.1.2: per-channel z-score (fit on train split only to avoid leakage!)
        mean = X_tr.mean(axis=(0, 2), keepdims=True)
        std = X_tr.std(axis=(0, 2), keepdims=True) + 1e-8
        X_tr = (X_tr - mean) / std
        X_te = (X_te - mean) / std
        train_ds = TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr))
        test_ds = TensorDataset(torch.from_numpy(X_te), torch.from_numpy(y_te))
        return train_ds, test_ds, tuple(X_tr.shape[1:]), int(len(np.unique(y_tr)))

    elif name == "mnist":
        tf = transforms.Compose([transforms.ToTensor()])
        tr = datasets.MNIST(os.path.join(data_root, "mnist"), train=True, download=True, transform=tf)
        te = datasets.MNIST(os.path.join(data_root, "mnist"), train=False, download=True, transform=tf)
        # Pre-stack in memory for ultra-fast GPU epochs (60k x 28 x 28 is only 188 MB!)
        X_tr = tr.data.float() / 255.0
        y_tr = tr.targets.long()
        X_te = te.data.float() / 255.0
        y_te = te.targets.long()
        return TensorDataset(X_tr, y_tr), TensorDataset(X_te, y_te), (28, 28), 10

    elif name in ("fmnist", "fashion-mnist", "fashion_mnist"):
        pt_cache = os.path.join(data_root, "fmnist_hf", "fmnist_tensors.pt")
        if os.path.exists(pt_cache):
            obj = torch.load(pt_cache, weights_only=True)
            return TensorDataset(obj["X_tr"], obj["y_tr"]), TensorDataset(obj["X_te"], obj["y_te"]), (28, 28), 10
        pq_tr = os.path.join(data_root, "fmnist_hf", "train.parquet")
        pq_te = os.path.join(data_root, "fmnist_hf", "test.parquet")
        if os.path.exists(pq_tr) and os.path.exists(pq_te):
            import io
            import pandas as pd
            from PIL import Image
            def _read_pq(p):
                df = pd.read_parquet(p)
                imgs = [np.array(Image.open(io.BytesIO(x["bytes"])), dtype=np.float32) / 255.0 for x in df["image"]]
                X = torch.from_numpy(np.stack(imgs, axis=0))
                y = torch.from_numpy(np.array(df["label"].to_numpy(dtype=np.int64), copy=True))
                return X, y
            X_tr, y_tr = _read_pq(pq_tr)
            X_te, y_te = _read_pq(pq_te)
            torch.save({"X_tr": X_tr, "y_tr": y_tr, "X_te": X_te, "y_te": y_te}, pt_cache)
            return TensorDataset(X_tr, y_tr), TensorDataset(X_te, y_te), (28, 28), 10
        tf = transforms.Compose([transforms.ToTensor()])
        tr = datasets.FashionMNIST(os.path.join(data_root, "fmnist"), train=True, download=True, transform=tf)
        te = datasets.FashionMNIST(os.path.join(data_root, "fmnist"), train=False, download=True, transform=tf)
        X_tr = tr.data.float() / 255.0
        y_tr = tr.targets.long()
        X_te = te.data.float() / 255.0
        y_te = te.targets.long()
        return TensorDataset(X_tr, y_tr), TensorDataset(X_te, y_te), (28, 28), 10

    elif name in ("cifar10", "cifar-10"):
        c_dir = os.path.join(data_root, "cifar10")
        os.makedirs(c_dir, exist_ok=True)
        if not os.path.exists(os.path.join(c_dir, "cifar-10-batches-py")):
            pub_tgz = os.environ.get("CIFAR10_TAR", "")
            if os.path.exists(pub_tgz):
                import tarfile
                with tarfile.open(pub_tgz, "r:gz") as tar:
                    tar.extractall(c_dir)
        tr = datasets.CIFAR10(c_dir, train=True, download=not os.path.exists(os.path.join(c_dir, "cifar-10-batches-py")))
        te = datasets.CIFAR10(c_dir, train=False, download=False)
        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        X_tr = (torch.from_numpy(tr.data).permute(0, 3, 1, 2).float() / 255.0 - mean) / std
        y_tr = torch.tensor(tr.targets, dtype=torch.long)
        X_te = (torch.from_numpy(te.data).permute(0, 3, 1, 2).float() / 255.0 - mean) / std
        y_te = torch.tensor(te.targets, dtype=torch.long)
        return TensorDataset(X_tr, y_tr), TensorDataset(X_te, y_te), (3, 32, 32), 10

    elif name in ("stl10", "stl-10"):
        pt_cache = os.path.join(data_root, "stl10_hf", "stl10_tensors.pt")
        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        if os.path.exists(pt_cache):
            obj = torch.load(pt_cache, weights_only=True)
            return TensorDataset(obj["X_tr"], obj["y_tr"]), TensorDataset(obj["X_te"], obj["y_te"]), (3, 96, 96), 10
        pq_tr = os.path.join(data_root, "stl10_hf", "train.parquet")
        pq_te = os.path.join(data_root, "stl10_hf", "test.parquet")
        if os.path.exists(pq_tr) and os.path.exists(pq_te):
            import io
            import pandas as pd
            from PIL import Image
            def _read_stl(p):
                df = pd.read_parquet(p)
                imgs = [np.array(Image.open(io.BytesIO(x["bytes"])).convert("RGB"), dtype=np.float32) / 255.0 for x in df["image"]]
                X = (torch.from_numpy(np.stack(imgs, axis=0)).permute(0, 3, 1, 2) - mean) / std
                y = torch.from_numpy(np.array(df["label"].to_numpy(dtype=np.int64), copy=True))
                return X, y
            X_tr, y_tr = _read_stl(pq_tr)
            X_te, y_te = _read_stl(pq_te)
            torch.save({"X_tr": X_tr, "y_tr": y_tr, "X_te": X_te, "y_te": y_te}, pt_cache)
            return TensorDataset(X_tr, y_tr), TensorDataset(X_te, y_te), (3, 96, 96), 10
        tr = datasets.STL10(os.path.join(data_root, "stl10"), split="train", download=True)
        te = datasets.STL10(os.path.join(data_root, "stl10"), split="test", download=True)
        X_tr = (torch.from_numpy(tr.data).float() / 255.0 - mean) / std
        y_tr = torch.from_numpy(tr.labels).long()
        X_te = (torch.from_numpy(te.data).float() / 255.0 - mean) / std
        y_te = torch.from_numpy(te.labels).long()
        return TensorDataset(X_tr, y_tr), TensorDataset(X_te, y_te), (3, 96, 96), 10

    else:
        raise ValueError(f"Unknown dataset: {name}")
