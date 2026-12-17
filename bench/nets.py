"""RUL 비교 모델의 신경망 (PyTorch): 시퀀스(구간별 특징)와 정적 특징 → 값 하나."""

import torch
from torch import nn


class LstmRegressor(nn.Module):
    def __init__(self, n_step: int, n_static: int, hidden: int):
        super().__init__()
        self.lstm = nn.LSTM(n_step, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden + n_static, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, seq, static):
        _, (h, _) = self.lstm(seq)
        return self.head(torch.cat([h[-1], static], dim=1))


class CnnRegressor(nn.Module):
    """1D-CNN: 팽창 합성곱 두 층 → 시간 평균과 마지막 칸을 정적 특징과 합친다."""

    def __init__(self, n_step: int, n_static: int, channels: int, kernel: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(n_step, channels, kernel, padding="same"), nn.ReLU(),
            nn.Conv1d(channels, channels, kernel, padding="same", dilation=2), nn.ReLU(),
        )
        self.head = nn.Sequential(nn.Linear(2 * channels + n_static, channels), nn.ReLU(), nn.Linear(channels, 1))

    def forward(self, seq, static):
        h = self.conv(seq.transpose(1, 2))  # (배치, 채널, 시간)
        return self.head(torch.cat([h.mean(dim=2), h[:, :, -1], static], dim=1))
