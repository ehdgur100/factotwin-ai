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


class _ResidualConvBlock(nn.Module):
    """팽창 합성곱(dilation) 기반 1D 잔차 블록."""

    def __init__(self, channels: int, dilation: int, dropout: float = 0.10) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=3, padding=dilation, dilation=dilation),
            nn.BatchNorm1d(channels),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Conv1d(channels, channels, kernel_size=3, padding=dilation, dilation=dilation),
            nn.BatchNorm1d(channels),
        )
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.net(x))


class TemporalCNN1DNet(nn.Module):
    """센서 시계열(B, C, T)을 입력받아 잔여 수명(RUL)을 예측하는 팽창 잔차 TCN + 어텐션 풀링."""

    def __init__(self, in_channels: int, hidden: int = 64, dropout: float = 0.10) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, hidden, kernel_size=5, padding=2),
            nn.BatchNorm1d(hidden),
            nn.SiLU(),
        )
        self.block1 = _ResidualConvBlock(hidden, dilation=1, dropout=dropout)
        self.block2 = _ResidualConvBlock(hidden, dilation=2, dropout=dropout)
        self.block3 = _ResidualConvBlock(hidden, dilation=4, dropout=dropout)
        self.attn = nn.Sequential(
            nn.Conv1d(hidden, max(16, hidden // 2), kernel_size=1),
            nn.SiLU(),
            nn.Conv1d(max(16, hidden // 2), 1, kernel_size=1),
        )
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Sequential(
            nn.Linear(hidden * 3, 64),
            nn.SiLU(),
            nn.Dropout(min(0.4, dropout + 0.05)),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.block3(self.block2(self.block1(self.stem(x))))
        last_f = h[:, :, -1]
        weights = torch.softmax(self.attn(h), dim=-1)
        attn_f = torch.sum(h * weights, dim=-1)
        avg_f = self.avg_pool(h).squeeze(-1)
        feat = torch.cat([last_f, attn_f, avg_f], dim=1)
        return self.head(feat).squeeze(-1)


class PyTorchRulCNN:
    def __init__(
        self,
        in_channels: int,
        *,
        hidden: int = 64,
        dropout: float = 0.10,
        epochs: int = 45,
        batch_size: int = 128,
        lr: float = 1.5e-3,
        weight_decay: float = 5e-4,
        patience: int = 12,
        seed: int = 42,
        device: str = "cpu",
    ) -> None:
        self.in_channels = in_channels
        self.hidden = hidden
        self.dropout = dropout
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.weight_decay = weight_decay
        self.patience = patience
        self.seed = seed
        self.device = torch.device(device)
        torch.manual_seed(seed)
        np.random.seed(seed)
        self.net = TemporalCNN1DNet(in_channels, hidden=hidden, dropout=dropout).to(self.device)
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

        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.epochs)
        loss_fn = nn.SmoothL1Loss(beta=8.0, reduction="none")

        best_rmse = float("inf")
        stale = 0
        best_state = {k: v.detach().cpu().clone() for k, v in self.net.state_dict().items()}

        for _epoch in range(self.epochs):
            self.net.train()
            for xb, yb in loader:
                xb = xb.to(self.device)
                yb = yb.to(self.device)
                opt.zero_grad(set_to_none=True)
                pred = self.net(xb)
                raw_loss = loss_fn(pred, yb)
                # PHM08 비대칭 특성 반영: 잔여 수명 과대예측(지연 경보)에 1.15배 가중치
                asym_weight = torch.where(pred > yb, 1.15, 1.0)
                loss = torch.mean(raw_loss * asym_weight)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 2.0)
                opt.step()
            sched.step()

            self.net.eval()
            with torch.no_grad():
                val_pred = np.clip(self.net(xva_t).cpu().numpy(), 0.0, 125.0)
            val_rmse = float(np.sqrt(np.mean((val_pred - yva_t) ** 2)))
            if val_rmse < best_rmse:
                best_rmse = val_rmse
                stale = 0
                best_state = {k: v.detach().cpu().clone() for k, v in self.net.state_dict().items()}
            else:
                stale += 1
                if self.patience > 0 and stale >= self.patience:
                    break

        self.net.load_state_dict(best_state)
        return {"best_val_rmse": best_rmse}

    def predict(self, X: np.ndarray) -> np.ndarray:
        xn = self._transform(X)
        self.net.eval()
        with torch.no_grad():
            out = self.net(torch.from_numpy(xn).to(self.device)).cpu().numpy()
        return np.clip(out, 0.0, 125.0).astype(np.float32)


class _TabularResBlock(nn.Module):
    def __init__(self, hidden: int, dropout: float = 0.15) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
        )
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.block(x))


class TabularFailureNet(nn.Module):
    """AI4I 2020 물리 피처 기반 고장 확률 분류용 2블록 잔차 MLP."""

    def __init__(self, in_features: int, hidden: int = 96) -> None:
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(in_features, hidden), nn.LayerNorm(hidden), nn.SiLU())
        self.block1 = _TabularResBlock(hidden, dropout=0.15)
        self.block2 = _TabularResBlock(hidden, dropout=0.15)
        self.out = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.inp(x)
        h = self.block2(self.block1(h))
        return self.out(h).squeeze(-1)


class PyTorchFailureMLP:
    def __init__(
        self,
        in_features: int,
        *,
        hidden: int = 96,
        epochs: int = 45,
        batch_size: int = 128,
        lr: float = 1.5e-3,
        max_pos_weight: float = 10.0,
        seed: int = 42,
        device: str = "cpu",
    ) -> None:
        self.in_features = in_features
        self.hidden = hidden
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.max_pos_weight = max_pos_weight
        self.device = torch.device(device)
        torch.manual_seed(seed)
        np.random.seed(seed)
        self.net = TabularFailureNet(in_features, hidden=hidden).to(self.device)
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
        pos_weight = torch.tensor(
            [min(self.max_pos_weight, neg / pos)], dtype=torch.float32, device=self.device
        )

        loader = DataLoader(
            TensorDataset(torch.from_numpy(xtr), torch.from_numpy(y_train.astype(np.float32))),
            batch_size=self.batch_size,
            shuffle=True,
        )
        xva_t = torch.from_numpy(xva).to(self.device)
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=3e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.epochs)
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
            sched.step()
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
