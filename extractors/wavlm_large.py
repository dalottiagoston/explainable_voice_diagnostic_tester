from pathlib import Path
from typing import List, Tuple, Optional
import numpy as np
import pandas as pd

_AVAILABLE = False
_IMPORT_ERROR = None

try:
    import torch
    import torchaudio

    # Ugyanaz a patch, mint a többi extractorban
    if not hasattr(torchaudio, "list_audio_backends"):

        def list_audio_backends():
            return ["sox_io"]

        torchaudio.list_audio_backends = list_audio_backends  # type: ignore

    from transformers import WavLMModel, Wav2Vec2FeatureExtractor

    from utils.audio import load_audio_mono_resample

    _AVAILABLE = True
except Exception as e:  # pragma: no cover
    torch = None  # type: ignore
    _AVAILABLE = False
    _IMPORT_ERROR = e


def extract(
    paths: List[Path],
    device: str = "cpu",
    target_sr: int = 16000,
    save_csv: Optional[Path] = None,
    logger=None,
) -> Tuple[np.ndarray, list]:

    if not _AVAILABLE or torch is None:
        msg = "WavLM-large extractor stack not available."
        if _IMPORT_ERROR is not None:
            msg += f" Details: {_IMPORT_ERROR!r}"
        raise ImportError(msg)

    if logger:
        logger.info(
            f"WavLM-large: loading pretrained model on {device} (safetensors only)"
        )

    # Feature extractor betöltése
    feat_extractor = Wav2Vec2FeatureExtractor.from_pretrained("microsoft/wavlm-large")

    model = WavLMModel.from_pretrained(
        "microsoft/wavlm-large",
        use_safetensors=True,
    )
    model = model.to(device)
    model.eval()

    feats = []
    ids: List[str] = []

    # 30 mp szegmenshossz mintában (16 kHz-en)
    segment_len_samples = int(30 * target_sr)

    for i, p in enumerate(paths):
        try:
            # Általános loader: 16 kHz, mono jel (1, T)
            wav = load_audio_mono_resample(p, target_sr=target_sr, logger=logger)
            waveform = wav.squeeze(0)  # (T,)

            total_len = int(waveform.shape[0])
            if total_len == 0:
                raise ValueError("Empty waveform after loading/resampling.")

            segment_embs = []

            # 30 mp-es szeletelés
            for start in range(0, total_len, segment_len_samples):
                end = min(start + segment_len_samples, total_len)
                seg = waveform[start:end]  # (seg_len,)

                if seg.numel() == 0:
                    continue

                seg_np = seg.cpu().numpy()

                # HF feature extractor: normalizálás, padding, stb.
                inputs = feat_extractor(
                    seg_np,
                    sampling_rate=target_sr,
                    return_tensors="pt",
                )
                input_values = inputs["input_values"].to(device)  # (1, T')
                attention_mask = inputs.get("attention_mask")
                if attention_mask is not None:
                    attention_mask = attention_mask.to(device)

                with torch.no_grad():
                    if attention_mask is not None:
                        outputs = model(input_values, attention_mask=attention_mask)
                    else:
                        outputs = model(input_values)

                    # last_hidden_state: (B, T, D)
                    hidden = outputs.last_hidden_state
                    # időbeli átlag pooling: (B, T, D) -> (B, D)
                    emb = hidden.mean(dim=1).squeeze(0)  # (D,)

                segment_embs.append(emb)

            if not segment_embs:
                # fallback, elvileg nem kéne ide jutni
                hidden_size = getattr(getattr(model, "config", None), "hidden_size", 1024)
                vec = np.full((hidden_size,), np.nan, dtype=float)
            else:
                # szegmens-embeddingek átlaga: (S, D) -> (D,)
                emb_stack = torch.stack(segment_embs, dim=0)  # (S, D)
                emb_mean = emb_stack.mean(dim=0)
                vec = emb_mean.cpu().numpy()

            feats.append(vec)
            ids.append(p.name)

        except Exception as e:  # pragma: no cover - egyedi fájlhibák
            if logger:
                logger.warning(f"WavLM-large failed on {p}: {e}")
            hidden_size = getattr(getattr(model, "config", None), "hidden_size", 1024)
            feats.append(np.full((hidden_size,), np.nan, dtype=float))
            ids.append(p.name)

        if logger and (i + 1) % 10 == 0:
            logger.info(f"WavLM-large: processed {i+1}/{len(paths)}")

    X = np.vstack(feats)  # (N, D)
    feature_names = [f"wavlm_large_{i}" for i in range(X.shape[1])]

    # Mentés CSV-be (ID + featurek)
    df = pd.DataFrame(X, columns=feature_names)
    df.insert(0, "ID", ids)
    if save_csv is not None:
        save_csv = Path(save_csv)
        save_csv.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(save_csv, index=False)

    return X, feature_names
