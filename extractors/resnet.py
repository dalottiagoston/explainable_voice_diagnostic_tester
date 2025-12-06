from pathlib import Path
from typing import List, Tuple, Optional
import numpy as np, pandas as pd

_AVAILABLE = False
_IMPORT_ERROR = None

try:
    import torch, torchaudio

    if not hasattr(torchaudio, "list_audio_backends"):

        def list_audio_backends():
            return ["sox_io"]

        torchaudio.list_audio_backends = list_audio_backends  # type: ignore

    try:
        from speechbrain.inference.speaker import EncoderClassifier
    except Exception:
        from speechbrain.pretrained import EncoderClassifier

    from utils.audio import load_audio_mono_resample

    _AVAILABLE = True
except Exception as e:
    torch = None
    _AVAILABLE = False
    _IMPORT_ERROR = e


def extract(
    paths: List[Path],
    device: str = "cpu",
    target_sr: int = 16000,
    save_csv: Path = None,
    logger=None,
) -> Tuple[np.ndarray, list]:

    if not _AVAILABLE or torch is None:
        msg = "ResNet extractor stack not available."
        if _IMPORT_ERROR is not None:
            msg += f" Details: {_IMPORT_ERROR!r}"
        raise ImportError(msg)

    if logger:
        logger.info(f"ResNet: loading pretrained model on {device}")

    classifier = EncoderClassifier.from_hparams(
        source="speechbrain/spkrec-resnet-voxceleb",
        run_opts={"device": device},
    )

    feats = []
    ids = []

    for i, p in enumerate(paths):
        try:
            wav = load_audio_mono_resample(p, target_sr=target_sr, logger=logger).to(
                device
            )
            with torch.no_grad():
                emb = classifier.encode_batch(wav)
            vec = emb.squeeze().cpu().numpy()
            feats.append(vec)
            ids.append(p.name)
        except Exception as e:
            if logger:
                logger.warning(f"ResNet failed on {p}: {e}")
            # ResNet embedding tipikusan 256 dimenziós
            feats.append(np.full((256,), np.nan))
            ids.append(p.name)

        if logger and (i + 1) % 10 == 0:
            logger.info(f"ResNet: processed {i+1}/{len(paths)}")

    X = np.vstack(feats)
    feature_names = [f"resnet_{i}" for i in range(X.shape[1])]

    df = pd.DataFrame(X, columns=feature_names)
    df.insert(0, "ID", ids)
    if save_csv is not None:
        save_csv.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(save_csv, index=False)

    return X, feature_names
