"""Writes the NeMo log-mel references of audioProcessor_test.go and melStream_test.go into a folder.

The features follow nemo/collections/asr/parts/preprocessing/features.py FilterbankFeatures.forward (NeMo main, 2026)
in inference mode, written out with torch so NeMo itself need not be installed:

    pre-emphasis 0.97 (x[0] kept) -> torch.stft(n_fft=512, hop=160, win=400, center=True, pad_mode="constant",
    symmetric Hann window) -> sqrt(re^2 + im^2) ** 2 -> librosa Slaney mel filterbank -> log(x + 2^-24)
    -> normalize_batch("per_feature") over the valid frames -> the first (n + 2*(n_fft//2) - n_fft) // hop frames

Files (raw little endian float32):

    nemo_logmel_pcm.f32             the input signal, 12037 samples at 16 kHz (tones, a chirp, noise, a silent gap)
    librosa_mel_fb_80.f32           librosa.filters.mel(sr=16000, n_fft=512, n_mels=80, norm="slaney"), [80][257]
    nemo_logmel_per_feature_80.f32  80 mels, normalize="per_feature" (parakeet's preprocessor), [80][frames]
    nemo_logmel_na_128.f32          128 mels, normalize="NA" (nemotron's preprocessor), [128][frames]

Usage (offline, with torch, numpy and librosa):

    python3 gen_nemo_logmel_reference.py .
"""

import os
import sys

import librosa
import numpy as np
import torch

SR, N_FFT, HOP, WIN = 16000, 512, 160, 400


def signal():
    n = 12037
    t = np.arange(n) / SR
    rng = np.random.default_rng(7)
    x = 0.3 * np.sin(2 * np.pi * 220 * t) + 0.1 * np.sin(2 * np.pi * 3100 * t)
    x += 0.2 * np.sin(2 * np.pi * (300 + 2500 * t) * t)
    x += 0.05 * rng.standard_normal(n)
    x[5000:6200] = 0.0
    return x.astype(np.float32)


def features(pcm, fb, normalize):
    x = torch.from_numpy(pcm)[None]
    seq = (x.shape[1] + 2 * (N_FFT // 2) - N_FFT) // HOP
    x = torch.cat((x[:, 0].unsqueeze(1), x[:, 1:] - 0.97 * x[:, :-1]), dim=1)
    spec = torch.stft(x, n_fft=N_FFT, hop_length=HOP, win_length=WIN, center=True,
                      window=torch.hann_window(WIN, periodic=False), return_complex=True, pad_mode="constant")
    spec = torch.view_as_real(spec)
    power = torch.sqrt(spec.pow(2).sum(-1)).pow(2.0)
    mel = torch.log(torch.matmul(torch.from_numpy(fb), power[0]) + 2 ** -24)
    mel = mel[:, :seq]
    if normalize == "per_feature":
        ref = mel[:, :1]
        mean = ref + (mel - ref).sum(1, keepdim=True) / seq
        std = torch.sqrt(((mel - mean) ** 2).sum(1, keepdim=True) / (seq - 1)) + 1e-5
        mel = (mel - mean) / std
    return mel.numpy().astype(np.float32)


def main(out):
    pcm = signal()
    pcm.tofile(os.path.join(out, "nemo_logmel_pcm.f32"))
    fb80 = librosa.filters.mel(sr=SR, n_fft=N_FFT, n_mels=80, fmin=0, fmax=SR / 2, htk=False, norm="slaney")
    fb128 = librosa.filters.mel(sr=SR, n_fft=N_FFT, n_mels=128, fmin=0, fmax=SR / 2, htk=False, norm="slaney")
    fb80.astype(np.float32).tofile(os.path.join(out, "librosa_mel_fb_80.f32"))
    features(pcm, fb80, "per_feature").tofile(os.path.join(out, "nemo_logmel_per_feature_80.f32"))
    features(pcm, fb128, "NA").tofile(os.path.join(out, "nemo_logmel_na_128.f32"))


if __name__ == "__main__":
    torch.set_grad_enabled(False)
    main(sys.argv[1])
