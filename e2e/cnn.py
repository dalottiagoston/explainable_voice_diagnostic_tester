# e2e/cnn.py
from pathlib import Path
import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    import torch.nn.functional as F
    import torchaudio
except Exception:
    torch = None


class SpeechCNN(nn.Module):
    """
    Egyszerű 2D CNN mel-spektrogramokra, beszéd/audio klasszifikációra.
    Struktúra:
      [Conv2d + BN + ReLU + MaxPool] x 3
      -> Global Avg Pool
      -> FC(128 -> 64) + ReLU + Dropout
      -> FC(64 -> n_classes)
    """
    def __init__(self, n_mels: int = 64, n_classes: int = 2, dropout: float = 0.3):
        super().__init__()

        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),

            # Block 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),

            # Block 3
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
        )

        # Globális átlag-pooling: (B, C, F, T) -> (B, C, 1, 1)
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))

        self.classifier = nn.Sequential(
            nn.Flatten(),               # (B, 128, 1, 1) -> (B, 128)
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(64, n_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.global_pool(x)
        x = self.classifier(x)
        return x


def _build_mel_transform(num_mels: int, sample_rate: int = 16000):
    """
    Mel-spektrogram + log-amplitúdó.
    Tipikus beállítások beszédre: n_fft=400 (~25ms), hop_length=160 (~10ms).
    """
    mel = torchaudio.transforms.MelSpectrogram(
        sample_rate=sample_rate,
        n_fft=400,
        win_length=400,
        hop_length=160,
        n_mels=num_mels,
        f_min=0.0,
        f_max=sample_rate / 2.0,
        power=2.0,
    )
    amp2db = torchaudio.transforms.AmplitudeToDB()
    return mel, amp2db


def _compute_logmels(paths, labels, num_mels=64, sample_rate=16000,
                     max_frames=None, logger=None):
    """
    - Beolvassa a wav-et
    - 16 kHz-re resample
    - Mel-spektrogram + log
    - per-példa normalizálás (z-score)
    - dinamikus hosszkezelés: középre vágás / nullával kitöltés target_frames-re
    Visszaad: X (N, 1, n_mels, target_frames), y (N,)
    """
    mel, amp2db = _build_mel_transform(num_mels=num_mels, sample_rate=sample_rate)

    specs = []
    lens = []
    ys = []

    for p, lab in zip(paths, labels):
        wav, sr = torchaudio.load(str(p))  # (ch, T)
        if sr != sample_rate:
            wav = torchaudio.functional.resample(wav, sr, sample_rate)

        # mono: átlag a csatornákon, ha több van
        if wav.size(0) > 1:
            wav = wav.mean(dim=0, keepdim=True)

        S = mel(wav)          # (1, n_mels, T)
        S = amp2db(S)

        # per-példa normalizálás (stabilabb tréning)
        mean = S.mean()
        std = S.std()
        S = (S - mean) / (std + 1e-6)

        specs.append(S)
        lens.append(S.size(-1))
        ys.append(lab)

    lens = np.array(lens, dtype=int)
    min_len = int(lens.min())
    max_len = int(lens.max())

    # célhossz: ha van max_frames, akkor arra limitálunk, különben a max hossz
    if max_frames is not None:
        target_frames = min(max_len, max_frames)
    else:
        target_frames = max_len

    if logger:
        logger.info(
            f"E2E CNN: mel time dimension min={min_len}, max={max_len}, "
            f"target_frames={target_frames}, n_files={len(paths)}"
        )

    # vágás / padding target_frames-re
    X = []
    for S in specs:
        T = S.size(-1)
        if T < target_frames:
            # jobbra padding nullákkal
            pad = target_frames - T
            S_padded = F.pad(S, (0, pad))  # (..., time)
        elif T > target_frames:
            # középre vágás
            start = (T - target_frames) // 2
            S_padded = S[..., start:start + target_frames]
        else:
            S_padded = S

        X.append(S_padded.numpy())

    X = np.stack(X, axis=0)          # (N, 1, n_mels, target_frames)
    y = np.array(ys, dtype=np.int64)

    return X, y


def train(paths,
          labels,
          out_dir: Path,
          num_mels: int = 64,
          epochs: int = 30,
          batch_size: int = 16,
          lr: float = 1e-3,
          device: str = "cpu",
          spec_augment: bool = True,
          early_stop_patience: int = 5,
          max_frames: int | None = None,
          logger=None):
    """
    End-to-end CNN tréning mel-spektrogramokon.

    paths:  wav fájlok útvonalai
    labels: 0/1 osztálycímkék
    out_dir: ide mentjük a modell súlyait (e2e_cnn.pt)
    max_frames: ha nem None, limitáljuk a mel idő-dimenzióját erre a hosszra
    """
    if torch is None:
        raise ImportError("torch / torchaudio szükséges az E2E CNN-hez.")

    out_dir.mkdir(parents=True, exist_ok=True)

    # device normalizálás
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    dev = torch.device(device)

    if logger:
        logger.info(f"E2E CNN training on {len(paths)} files, device={dev}")

    # 1) Mel-spektrogramok kiszámítása, dinamikus hosszkezeléssel
    X_np, y_np = _compute_logmels(
        paths,
        labels,
        num_mels=num_mels,
        sample_rate=16000,
        max_frames=max_frames,
        logger=logger,
    )

    # 2) TensorDataset
    X_t = torch.tensor(X_np, dtype=torch.float32)   # (N, 1, n_mels, T)
    y_t = torch.tensor(y_np, dtype=torch.long)      # (N,)

    dataset = torch.utils.data.TensorDataset(X_t, y_t)
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
    )

    # 3) Modell, loss, optimizer
    n_classes = int(len(np.unique(y_np)))
    model = SpeechCNN(n_mels=num_mels, n_classes=n_classes).to(dev)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)

    # SpecAugment (freq + time masking)
    freq_mask = None
    time_mask = None
    if spec_augment:
        freq_mask = torchaudio.transforms.FrequencyMasking(freq_mask_param=8)
        time_mask = torchaudio.transforms.TimeMasking(time_mask_param=20)

    best_loss = float("inf")
    bad_epochs = 0
    best_path = out_dir / "e2e_cnn.pt"

    # 4) Tréning loop
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0
        loss_sum = 0.0
        correct = 0

        for xb, yb in loader:
            xb = xb.to(dev)   # (B, 1, n_mels, T)
            yb = yb.to(dev)

            # SpecAugment csak tréningnél
            if spec_augment and freq_mask is not None and time_mask is not None:
                xb = freq_mask(xb)
                xb = time_mask(xb)

            optimizer.zero_grad()
            logits = model(xb)      # (B, n_classes)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

            batch_size_actual = xb.size(0)
            total += batch_size_actual
            loss_sum += float(loss) * batch_size_actual
            preds = logits.argmax(dim=1)
            correct += (preds == yb).sum().item()

        avg_loss = loss_sum / max(total, 1)
        acc = correct / max(total, 1)

        if logger:
            logger.info(f"[E2E CNN][E{epoch:02d}] loss={avg_loss:.4f} acc={acc:.4f}")

        # early stopping best_loss alapján
        if avg_loss < best_loss:
            best_loss = avg_loss
            bad_epochs = 0
            torch.save(model.state_dict(), best_path)
        else:
            bad_epochs += 1
            if bad_epochs >= early_stop_patience:
                if logger:
                    logger.info("E2E CNN: early stopping triggered.")
                break

    if logger:
        logger.info(f"E2E CNN finished, best model saved to: {best_path}")

    return best_path
