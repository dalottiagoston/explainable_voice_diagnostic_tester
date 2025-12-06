from pathlib import Path
from typing import Union, Optional

try:
    import torch
    import torchaudio

    # Ugyanaz a torchaudio patch, mint az extractornál: biztosítsuk, hogy legyen backend lista
    if not hasattr(torchaudio, "list_audio_backends"):

        def list_audio_backends():
            return ["sox_io"]

        torchaudio.list_audio_backends = list_audio_backends  # type: ignore

    _AVAILABLE = True
    _IMPORT_ERROR: Optional[Exception] = None
except Exception as e:  # pragma: no cover
    torch = None  # type: ignore
    torchaudio = None  # type: ignore
    _AVAILABLE = False
    _IMPORT_ERROR = e


def load_audio_mono_resample(
    path: Union[str, Path],
    target_sr: int = 16000,
    logger=None,
):

    if not _AVAILABLE or torch is None or torchaudio is None:
        msg = "load_audio_mono_resample: torch/torchaudio stack not available."
        if _IMPORT_ERROR is not None:
            msg += f" Details: {_IMPORT_ERROR!r}"
        raise ImportError(msg)

    p = Path(path)

    wav, sr = torchaudio.load(str(p))  # (channels, T)

    if sr != target_sr:
        if logger:
            logger.info(f"Resampling '{p.name}' from {sr} Hz to {target_sr} Hz")
        wav = torchaudio.functional.resample(wav, sr, target_sr)

    # Mono: ha több csatorna van, átlag a csatornákon
    if wav.size(0) > 1:
        wav = wav.mean(dim=0, keepdim=True)

    return wav
