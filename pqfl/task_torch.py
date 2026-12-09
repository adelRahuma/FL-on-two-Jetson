"""MNIST workload with PyTorch: a small CNN, used on the PC and on the Jetsons.

Reproducibility (so PC and Jetson runs can be compared):
  * the data split is deterministic: client k of n trains on training images k, k+n, k+2n, ...
  * --seed fixes the initial weights (server), the shuffling order and the dropout-free training
    (clients); GPU kernels can still differ by tiny amounts between devices, so results match
    closely but not bit-for-bit across hardware.

GPU use: the device is chosen automatically ('cuda' when PyTorch sees a GPU). `describe()`
reports which device and GPU were used, and `last_stats` holds per-round timing and peak GPU
memory, which the client writes to its CSV as evidence that the GPU did the training.

On the Jetson, install the PyTorch and torchvision wheels NVIDIA publishes for your JetPack
release, otherwise PyTorch may not see the GPU.
"""
from __future__ import annotations

import platform
import time

import numpy as np

NUM_CLASSES = 10


class TorchTask:
    def __init__(self, partition: int = 0, num_partitions: int = 2, data_dir: str = "./data",
                 device: str | None = None, seed: int = 0, batch_size: int = 64, lr: float = 0.01,
                 load_train: bool = True, download: bool = True):
        import torch
        from torch.utils.data import DataLoader, Subset
        from torchvision import datasets, transforms

        self.torch = torch
        self.seed = seed
        self.lr = lr
        torch.manual_seed(seed)
        np.random.seed(seed)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
        self.test_set = datasets.MNIST(data_dir, train=False, download=download, transform=tf)
        self.test_loader = DataLoader(self.test_set, batch_size=256)
        self.n_train = 0
        if load_train:
            train = datasets.MNIST(data_dir, train=True, download=download, transform=tf)
            idx = np.arange(len(train))[partition::num_partitions]   # deterministic split
            self.n_train = len(idx)
            g = torch.Generator().manual_seed(seed + partition)       # fixed shuffling order
            self.train_loader = DataLoader(Subset(train, idx.tolist()), batch_size=batch_size,
                                           shuffle=True, generator=g)
        self.model = self._net().to(self.device)
        self.last_stats: dict = {}

    # ------------------------------------------------------------------ model
    def _net(self):
        nn = self.torch.nn
        return nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Linear(32 * 7 * 7, 128), nn.ReLU(), nn.Linear(128, NUM_CLASSES),
        )

    def init_weights(self):
        return [v.detach().cpu().numpy() for v in self.model.state_dict().values()]

    def set_weights(self, weights):
        keys = list(self.model.state_dict().keys())
        if len(keys) != len(weights):
            raise ValueError(f"model has {len(keys)} tensors, received {len(weights)}")
        state = {}
        for k, w, cur in zip(keys, weights, self.model.state_dict().values()):
            if tuple(w.shape) != tuple(cur.shape):
                raise ValueError(f"shape mismatch for {k}: model {tuple(cur.shape)}, received {tuple(w.shape)}")
            state[k] = self.torch.tensor(w)
        self.model.load_state_dict(state, strict=True)

    _set = set_weights  # backwards compatibility

    def _sync(self):
        if self.device.startswith("cuda"):
            self.torch.cuda.synchronize()

    # ------------------------------------------------------------------ device report
    def describe(self) -> dict:
        t = self.torch
        info = {
            "device": self.device,
            "cuda_available": bool(t.cuda.is_available()),
            "gpu_name": t.cuda.get_device_name(0) if t.cuda.is_available() else "",
            "torch_version": t.__version__,
            "cuda_version": t.version.cuda or "",
            "hostname": platform.node(),
            "machine": platform.machine(),
        }
        return info

    # ------------------------------------------------------------------ train / evaluate
    def train(self, weights, epochs: int = 1, lr: float | None = None, **_):
        t = self.torch
        self.set_weights(weights)
        opt = t.optim.SGD(self.model.parameters(), lr=lr or self.lr, momentum=0.9)
        loss_fn = t.nn.CrossEntropyLoss()
        self.model.train()
        if self.device.startswith("cuda"):
            t.cuda.reset_peak_memory_stats()
        self._sync()
        t0 = time.perf_counter()
        total_loss, correct, seen = 0.0, 0, 0
        for _ in range(epochs):
            for x, y in self.train_loader:
                x, y = x.to(self.device), y.to(self.device)
                opt.zero_grad()
                out = self.model(x)
                loss = loss_fn(out, y)
                loss.backward()
                opt.step()
                total_loss += float(loss) * len(y)
                correct += int((out.argmax(1) == y).sum())
                seen += len(y)
        self._sync()
        self.last_stats = {
            "device": self.device,
            "train_compute_ms": (time.perf_counter() - t0) * 1e3,
            "train_loss": total_loss / max(seen, 1),
            "train_acc": correct / max(seen, 1),
            "gpu_mem_peak_mb": (t.cuda.max_memory_allocated() / 2**20) if self.device.startswith("cuda") else 0.0,
        }
        return self.init_weights(), self.n_train

    def evaluate(self, weights):
        t = self.torch
        self.set_weights(weights)
        self.model.eval()
        loss_fn = t.nn.CrossEntropyLoss(reduction="sum")
        loss, correct, n = 0.0, 0, 0
        with t.no_grad():
            for x, y in self.test_loader:
                x, y = x.to(self.device), y.to(self.device)
                out = self.model(x)
                loss += float(loss_fn(out, y))
                correct += int((out.argmax(1) == y).sum())
                n += len(y)
        return loss / n, correct / n

    # ------------------------------------------------------------------ inference helpers
    def predict_one(self, image_tensor):
        """Return (predicted class, confidence, milliseconds) for one image tensor (1x28x28)."""
        t = self.torch
        self.model.eval()
        with t.no_grad():
            self._sync()
            t0 = time.perf_counter()
            out = self.model(image_tensor.unsqueeze(0).to(self.device))
            prob = t.softmax(out, dim=1)
            conf, pred = prob.max(dim=1)
            pred_i, conf_f = int(pred), float(conf)    # forces the result back to the CPU
            self._sync()
            ms = (time.perf_counter() - t0) * 1e3
        return pred_i, conf_f, ms
