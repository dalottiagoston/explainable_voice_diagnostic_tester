
import os
from pathlib import Path
from typing import List, Tuple, Optional
import pandas as pd
AUDIO_EXTS = (".wav", ".flac", ".mp3", ".m4a")
def scan_folder(folder: Path, label: int, audio_exts=AUDIO_EXTS) -> List[Tuple[Path, int]]:
    items = []; 
    if not folder or not Path(folder).exists(): return items
    for root, _, files in os.walk(folder):
        for f in files:
            if f.lower().endswith(audio_exts): items.append((Path(root)/f, label))
    return items
def load_manifest(patient_dir: Path, healthy_dir: Path, audio_exts=AUDIO_EXTS, csv_manifest: Optional[Path]=None):
    if csv_manifest:
        df = pd.read_csv(csv_manifest); df["path"]=df["path"].apply(lambda p: Path(p)); df["label"]=df["label"].astype(int)
        return list(df[["path","label"]].itertuples(index=False, name=None))
    return scan_folder(patient_dir,1,audio_exts)+scan_folder(healthy_dir,0,audio_exts)
