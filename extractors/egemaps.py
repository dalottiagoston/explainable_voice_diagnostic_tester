from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd

try:
    import opensmile
except Exception as e:  # pragma: no cover
    opensmile = None
    _OPENSMILE_IMPORT_ERROR = e
else:
    _OPENSMILE_IMPORT_ERROR = None

# Általános audio loader (16 kHz, mono), ugyanaz, mint a DNN extractornál
try:
    from utils.audio import load_audio_mono_resample

    _HAS_AUDIO_LOADER = True
    _AUDIO_IMPORT_ERROR = None
except Exception as e:  # pragma: no cover
    load_audio_mono_resample = None  # type: ignore
    _HAS_AUDIO_LOADER = False
    _AUDIO_IMPORT_ERROR = e


def extract(
    paths: List[Path],
    sr: int = 16000,
    save_csv: Path | None = None,
    logger=None,
) -> Tuple[np.ndarray, list]:

    if opensmile is None:
        msg = "opensmile is not installed."
        if _OPENSMILE_IMPORT_ERROR is not None:
            msg += f" Details: {_OPENSMILE_IMPORT_ERROR!r}"
        raise ImportError(msg)

    if not _HAS_AUDIO_LOADER or load_audio_mono_resample is None:
        msg = "utils.audio.load_audio_mono_resample is not available for eGeMAPS."
        if _AUDIO_IMPORT_ERROR is not None:
            msg += f" Details: {_AUDIO_IMPORT_ERROR!r}"
        raise ImportError(msg)

    if logger:
        logger.info(
            f"eGeMAPS: starting extraction for {len(paths)} files "
            f"(resampled to {sr} Hz)"
        )

    # openSMILE konfiguráció: eGeMAPS v02, Functionals szint
    smile = opensmile.Smile(
        feature_set=opensmile.FeatureSet.eGeMAPSv02,
        feature_level=opensmile.FeatureLevel.Functionals,
        sampling_rate=sr if sr else None,
    )

    # Az elérhető feature nevek (stabil oszlop-sorrendhez és NaN kitöltéshez)
    base_cols = None
    if hasattr(smile, "feature_names"):
        try:
            base_cols = list(smile.feature_names)
        except Exception:
            base_cols = None

    rows: list[dict] = []

    for i, p in enumerate(paths):
        try:
            # 1) Általános előfeldolgozás: 16 kHz, mono
            wav = load_audio_mono_resample(p, target_sr=sr, logger=logger)
            signal = wav.squeeze(0).numpy()  # (T,)

            # 2) openSMILE eGeMAPS kinyerés resample-elt jelből
            df_sm = smile.process_signal(signal, sampling_rate=sr)

            # Az első sikeres fájlnál rögzítjük az oszloplistát (ha eddig nem tudtuk)
            if base_cols is None:
                base_cols = list(df_sm.columns)

            feature_dict = df_sm.iloc[0].to_dict()

            row = {"ID": p.name}
            for c in base_cols:
                row[c] = feature_dict.get(c, np.nan)

            rows.append(row)

        except Exception as e:  # pragma: no cover – fájlspecifikus hibák
            if logger:
                logger.warning(f"eGeMAPS extraction failed on {p}: {e}")

            # Ha még nincs base_cols, próbáljuk a smile.feature_names-ből
            if base_cols is None and hasattr(smile, "feature_names"):
                try:
                    base_cols = list(smile.feature_names)
                except Exception:
                    base_cols = []

            row = {"ID": p.name}
            # Hibás fájlokra NaN-nal töltjük fel a feature-öket
            for c in base_cols or []:
                row[c] = np.nan

            rows.append(row)

        if logger and (i + 1) % 10 == 0:
            logger.info(f"eGeMAPS: processed {i+1}/{len(paths)}")

    if not rows:
        raise RuntimeError("eGeMAPS: no rows produced, check input files / configuration.")

    df = pd.DataFrame(rows)

    # Ha valamiért nem tudtunk base_cols-t, vegyük a DataFrame oszlopait ID nélkül
    if base_cols is None:
        base_cols = [c for c in df.columns if c != "ID"]

    # Oszlopok rendezése: ID + featurek
    cols = ["ID"] + list(base_cols)
    df = df[cols]

    # Featuremátrix + nevek
    X = df[base_cols].to_numpy(dtype=float)
    feature_names = list(base_cols)

    # CSV mentés (ID + featurek)
    if save_csv is not None:
        save_csv = Path(save_csv)
        save_csv.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(save_csv, index=False)
        if logger:
            logger.info(f"eGeMAPS: features saved to {save_csv}")

    return X, feature_names
