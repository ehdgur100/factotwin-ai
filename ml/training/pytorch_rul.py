"""PyTorch 기반 시계열 1D-CNN RUL 회귀 모델(C-MAPSS) 및 Tabular MLP 고장 분류 모델(AI4I)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


def build_sequence_windows(
    df: pd.DataFrame,
    feature_cols: list[str],
    *,
    seq_len: int = 30,
    last_only: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """엔진 ID별로 과거 seq_len 사이클 시퀀스를 구성합니다(초기 짧은 구간은 첫 행 좌측 패딩)."""
    xs: list[np.ndarray] = []
    ys: list[float] = []
    for _uid, grp in df.sort_values(["unit_id", "cycle"]).groupby("unit_id", sort=False):
        mat = grp[feature_cols].to_numpy(dtype=np.float32)
        targets = grp["rul"].to_numpy(dtype=np.float32)
        if last_only:
            indices = [len(mat) - 1]
        else:
            indices = list(range(len(mat)))
        for idx in indices:
            start = idx - seq_len + 1
            if start >= 0:
                window = mat[start : idx + 1]
            else:
                pad = np.repeat(mat[0:1], -start, axis=0)
                window = np.vstack([pad, mat[0 : idx + 1]])
            xs.append(window.T)  # (channels=F, length=T)
            ys.append(float(targets[idx]))
    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.float32)


class TemporalCNN1DNet(nn.Module):
    """센서 시계열(B, C, T)을 입력받아 잔여 수명(RUL)을 예측하는 경량 1D-CNN."""

    def __init__(self, in_channels: int, hidden: int = 48) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(in_channels, hidden, kernel_size=5, padding=2),
            nn.BatchNorm1d(hidden),
            nn.SiLU(),
            nn.Conv1d(hidden, hidden, kernel_size=3, padding=1),
            nn.BatchNorm1d(hidden),
            nn.SiLU(),
            nn.Conv1d(hidden, hidden // 2, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(hidden // 2, 32),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.conv(x)).squeeze(-1)


class PyTorchRulCNN:
    def __init__(
        self,
        in_channels: int,
        *,
        epochs: int = 18,
        batch_size: int = 128,
        lr: float = 2e-3,
        seed: int = 42,
        device: str = "cpu",
    ) -> None:
        self.in_channels = in_channels
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.seed = seed
        self.device = torch.device(device)
        torch.manual_seed(seed)
        np.random.seed(seed)
        self.net = TemporalCNN1DNet(in_channels).to(self.device)
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None

    def _fit_norm(self, X: np.ndarray) -> None:
        self.mean_ = X.mean(axis=(0, 2), keepdims=True).astype(np.float32)
        self.std_ = np.maximum(X.std(axis=(0, 2), keepdims=True), 1e-5).astype(np.float32)

    def _transform(self, X: np.ndarray) -> np.ndarray:
        assert self.mean_ is not None and self.std_ is not None
        return ((X - self.mean_) / self.std_).astype(np.float32)

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
    ) -> dict[str, float]:
        self._fit_norm(X_train)
        xtr = self._transform(X_train)
        xva = self._transform(X_val)

        loader = DataLoader(
            TensorDataset(torch.from_numpy(xtr), torch.from_numpy(y_train.astype(np.float32))),
            batch_size=self.batch_size,
            shuffle=True,
        )
        xva_t = torch.from_numpy(xva).to(self.device)
        yva_t = y_val.astype(np.float32)

        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.epochs)
        loss_fn = nn.SmoothL1Loss(beta=10.0)

        best_rmse = float("inf")
        best_state = {k: v.detach().cpu().clone() for k, v in self.net.state_dict().items()}

        for _epoch in range(self.epochs):
            self.net.train()
            for xb, yb in loader:
                xb = xb.to(self.device)
                yb = yb.to(self.device)
                opt.zero_grad(set_to_none=True)
                pred = self.net(xb)
                loss = loss_fn(pred, yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 2.0)
                opt.step()
            sched.step()

            self.net.eval()
            with torch.no_grad():
                val_pred = self.net(xva_t).cpu().numpy()
            val_rmse = float(np.sqrt(np.mean((val_pred - yva_t) ** 2)))
            if val_rmse < best_rmse:
                best_rmse = val_rmse
                best_state = {k: v.detach().cpu().clone() for k, v in self.net.state_dict().items()}

        self.net.load_state_dict(best_state)
        return {"best_val_rmse": best_rmse}

    def predict(self, X: np.ndarray) -> np.ndarray:
        xn = self._transform(X)
        self.net.eval()
        with torch.no_grad():
            out = self.net(torch.from_numpy(xn).to(self.device)).cpu().numpy()
        return np.clip(out, 0.0, 125.0).astype(np.float32)


class TabularFailureNet(nn.Module):
    """AI4I 2020 물리 피처 기반 고장 확률 분류용 잔차 MLP."""

    def __init__(self, in_features: int, hidden: int = 64) -> None:
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(in_features, hidden), nn.LayerNorm(hidden), nn.SiLU())
        self.block = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
        )
        self.act = nn.SiLU()
        self.out = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.inp(x)
        h = self.act(h + self.block(h))
        return self.out(h).squeeze(-1)


class PyTorchFailureMLP:
    def __init__(
        self,
        in_features: int,
        *,
        epochs: int = 24,
        batch_size: int = 128,
        lr: float = 2e-3,
        seed: int = 42,
        device: str = "cpu",
    ) -> None:
        self.in_features = in_features
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.device = torch.device(device)
        torch.manual_seed(seed)
        np.random.seed(seed)
        self.net = TabularFailureNet(in_features).to(self.device)
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
    ) -> None:
        from sklearn.metrics import average_precision_score

        self.mean_ = X_train.mean(axis=0, keepdims=True).astype(np.float32)
        self.std_ = np.maximum(X_train.std(axis=0, keepdims=True), 1e-5).astype(np.float32)

        xtr = ((X_train - self.mean_) / self.std_).astype(np.float32)
        xva = ((X_val - self.mean_) / self.std_).astype(np.float32)

        pos = max(1.0, float(np.sum(y_train == 1)))
        neg = max(1.0, float(np.sum(y_train == 0)))
        pos_weight = torch.tensor([min(20.0, neg / pos)], dtype=torch.float32, device=self.device)

        loader = DataLoader(
            TensorDataset(torch.from_numpy(xtr), torch.from_numpy(y_train.astype(np.float32))),
            batch_size=self.batch_size,
            shuffle=True,
        )
        xva_t = torch.from_numpy(xva).to(self.device)
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=1e-4)
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

        best_ap = -1.0
        best_state = {k: v.detach().cpu().clone() for k, v in self.net.state_dict().items()}
        for _ in range(self.epochs):
            self.net.train()
            for xb, yb in loader:
                xb = xb.to(self.device)
                yb = yb.to(self.device)
                opt.zero_grad(set_to_none=True)
                loss = loss_fn(self.net(xb), yb)
                loss.backward()
                opt.step()
            self.net.eval()
            with torch.no_grad():
                probs = torch.sigmoid(self.net(xva_t)).cpu().numpy()
            ap = float(average_precision_score(y_val, probs))
            if ap > best_ap:
                best_ap = ap
                best_state = {k: v.detach().cpu().clone() for k, v in self.net.state_dict().items()}

        self.net.load_state_dict(best_state)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        assert self.mean_ is not None and self.std_ is not None
        xn = ((X - self.mean_) / self.std_).astype(np.float32)
        self.net.eval()
        with torch.no_grad():
            probs = torch.sigmoid(self.net(torch.from_numpy(xn).to(self.device))).cpu().numpy()
        return np.clip(probs, 0.0, 1.0).astype(np.float32)
