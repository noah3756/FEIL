import numpy as np
import torch
from scipy.fftpack import dct
from scipy.signal.windows import hamming
from torch import Tensor, nn


class ForceMFCCExtractor:
    """MFCC extractor for joint torque windows, kept equivalent to the original torque_act implementation."""

    def __init__(
        self,
        frame_length: int = 16,
        frame_step: int = 4,
        sampling_rate: int = 125,
        num_mel_filters: int = 15,
        num_ceps: int = 5,
        f0: int = 60,
        m0: int = 1,
    ) -> None:
        self.frame_length = frame_length
        self.frame_step = frame_step
        self.sampling_rate = sampling_rate
        self.num_mel_filters = num_mel_filters
        self.num_ceps = num_ceps
        self.f0 = f0
        self.m0 = m0

        self.hamming = hamming(frame_length)
        self.mel_filterbank = self._build_mel_filterbank()

    def _hz_to_mel(self, frequency: float) -> float:
        return self.m0 * np.log(1 + frequency / self.f0)

    def _mel_to_hz(self, mel: np.ndarray) -> np.ndarray:
        return self.f0 * (np.exp(mel / self.m0) - 1)

    def _build_mel_filterbank(self) -> np.ndarray:
        nfft = self.frame_length
        low_mel = self._hz_to_mel(0)
        high_mel = self._hz_to_mel(self.sampling_rate / 2)
        mel_points = np.linspace(low_mel, high_mel, self.num_mel_filters + 2)
        hz_points = self._mel_to_hz(mel_points)
        bins = np.floor((nfft + 1) * hz_points / self.sampling_rate).astype(int)

        filterbank = np.zeros((self.num_mel_filters, nfft // 2 + 1))
        for mel_idx in range(1, self.num_mel_filters + 1):
            left = bins[mel_idx - 1]
            center = bins[mel_idx]
            right = bins[mel_idx + 1]

            if center > left:
                for k in range(left, center):
                    filterbank[mel_idx - 1, k] = (k - left) / (center - left)
            if right > center:
                for k in range(center, right):
                    filterbank[mel_idx - 1, k] = (right - k) / (right - center)

        return filterbank

    def frame_signal(self, signal: np.ndarray) -> np.ndarray:
        n = len(signal)
        if n < self.frame_length:
            raise ValueError(f"Torque window length {n} is shorter than MFCC frame_length {self.frame_length}.")
        num_frames = 1 + int((n - self.frame_length) / self.frame_step)
        frames = np.zeros((num_frames, self.frame_length))
        for i in range(num_frames):
            start = i * self.frame_step
            frames[i] = signal[start : start + self.frame_length]
        return frames

    def extract(self, force_signal: np.ndarray) -> np.ndarray:
        frames = self.frame_signal(force_signal)
        frames *= self.hamming
        fft_frames = np.abs(np.fft.rfft(frames, axis=1))
        log_spectrum = np.log(np.maximum(fft_frames, 1e-12))
        mel_energy = np.dot(log_spectrum, self.mel_filterbank.T)
        return dct(mel_energy, type=2, axis=1, norm="ortho")[:, : self.num_ceps]


class TDNNForceEncoder(nn.Module):
    """TDNN over the MFCC sequence: (B, num_frames, torque_dim * num_ceps) -> (B, 1, dim_model)."""

    def __init__(self, input_dim: int, hidden_dim1: int = 256, hidden_dim2: int = 512, output_dim: int = 512):
        super().__init__()
        self.tdnn1 = nn.Conv1d(input_dim, hidden_dim1, kernel_size=5, stride=1, padding=2)
        self.tdnn2 = nn.Conv1d(hidden_dim1, hidden_dim2, kernel_size=5, stride=1, padding=2)
        self.tdnn3 = nn.Conv1d(hidden_dim2, hidden_dim2, kernel_size=5, stride=1, padding=2)
        self.fc1 = nn.Linear(hidden_dim2, hidden_dim2)
        self.fc2 = nn.Linear(hidden_dim2, output_dim)
        self.act = nn.LeakyReLU(0.1)

    def forward(self, mfcc: Tensor) -> Tensor:
        x = mfcc.transpose(1, 2)
        x = self.act(self.tdnn1(x))
        x = self.act(self.tdnn2(x))
        x = self.act(self.tdnn3(x))
        x, _ = torch.max(x, dim=2)
        x = self.act(self.fc1(x))
        x = self.fc2(x)
        return x.unsqueeze(1)
