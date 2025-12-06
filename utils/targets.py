
from pathlib import Path
import pandas as pd
def load_regression_targets(csv_path: Path):
    df = pd.read_csv(csv_path); cols=[c.strip().lower() for c in df.columns]; df.columns=cols
    assert "filename" in cols and "target" in cols, "regression_targets_csv must have columns: filename,target"
    df["filename"]=df["filename"].apply(lambda p: Path(p).name); return dict(zip(df["filename"], df["target"]))
