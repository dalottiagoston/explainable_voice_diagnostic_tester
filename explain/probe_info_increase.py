from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import LeaveOneOut
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline


def rmse(a, b) -> float:
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    return float(np.sqrt(np.mean((a - b) ** 2)))


def loo_rmse_ridge(X: np.ndarray, y: np.ndarray) -> float:
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    loo = LeaveOneOut()
    y_pred = np.zeros_like(y, float)

    for tr, te in loo.split(X):
        pipe = Pipeline(
            [
                ("sc", StandardScaler(with_mean=True, with_std=True)),
                ("rg", RidgeCV(alphas=np.logspace(-3, 3, 20))),
            ]
        )
        pipe.fit(X[tr], y[tr])
        y_pred[te] = pipe.predict(X[te])

    return rmse(y, y_pred)


def _infer_model_name_from_shap_file(
    dnn_branch_name: str, shap_top_list: Path
) -> str:
    stem = shap_top_list.stem  # pl. 'wavlm_large_svm_top_64'
    dnn_branch_name = str(dnn_branch_name)

    # 1) legegyszerűbb eset: a fájlnév prefixe pontosan a branch
    if stem.startswith(dnn_branch_name + "_"):
        rest = stem[len(dnn_branch_name) + 1 :]  # levágjuk a "branch_"-t
    else:
        # 2) robusztusabb: tokenekre bontva hasonlítjuk a prefixet
        stem_parts = stem.split("_")
        branch_parts = dnn_branch_name.split("_")
        if (
            len(stem_parts) > len(branch_parts)
            and stem_parts[: len(branch_parts)] == branch_parts
        ):
            rest = "_".join(stem_parts[len(branch_parts) :])
        else:
            # ha semmi sem illeszkedik, akkor az egész stemet vesszük "rest"-nek
            rest = stem

    # Most a "rest" elvileg ilyen mintájú: "{model_name}_top_{k}"
    parts = rest.split("_")
    model_name = "model"
    if len(parts) >= 3 and parts[-2] == "top":
        mn = "_".join(parts[:-2]).strip()
        if mn:
            model_name = mn

    return model_name


def run_probe(
    dnn_branch_name: str,
    dnn_csv: Path,
    egemaps_csv: Path,
    shap_top_list: Path,
    out_dir: Path,
    model_name: str | None = None,
    logger=None,
):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    shap_top_list = Path(shap_top_list)
    if model_name is None:
        model_name = _infer_model_name_from_shap_file(dnn_branch_name, shap_top_list)

    if logger:
        logger.info(
            f"[Probe/{dnn_branch_name}/{model_name}] "
            f"loading DNN={dnn_csv}, eGeMAPS={egemaps_csv}, SHAP={shap_top_list}"
        )

    dnn_csv = Path(dnn_csv)
    egemaps_csv = Path(egemaps_csv)

    df_dnn = pd.read_csv(dnn_csv)
    df_e = pd.read_csv(egemaps_csv)

    # SHAP top-lista: soronként egy feature-név
    top_names = [
        ln.strip()
        for ln in shap_top_list.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]

    # join DNN + eGeMAPS ID alapján
    df = df_dnn.merge(df_e, on="ID", how="inner")

    # csak DNN oszlopok (összes vs SHAP top)
    dnn_all_cols = [c for c in df_dnn.columns if c != "ID"]
    dnn_top_cols = [c for c in top_names if c in df.columns]

    if not dnn_top_cols:
        raise RuntimeError(
            f"No SHAP top columns matched between list and DNN CSV for "
            f"{dnn_branch_name}/{model_name}."
        )

    X_all = df[dnn_all_cols].to_numpy(float)
    X_top = df[dnn_top_cols].to_numpy(float)

    # eGeMAPS cél-jellemzők: minden nem-ID oszlop az eGeMAPS CSV-ben
    target_cols = [c for c in df_e.columns if c != "ID"]
    rows = []

    for i, t in enumerate(target_cols, 1):
        y = df[t].to_numpy(float)
        ra = loo_rmse_ridge(X_all, y)
        rt = loo_rmse_ridge(X_top, y)
        info = (ra / rt) * (1.0 / rt) if rt > 0 else np.nan
        rows.append(
            {
                "feature": t,
                "rmse_all": ra,
                "rmse_top": rt,
                "information_increase": info,
            }
        )
        if logger and (i % 10 == 0 or i == len(target_cols)):
            logger.info(
                f"[Probe/{dnn_branch_name}/{model_name}] "
                f"{i}/{len(target_cols)} | RMSE_all={ra:.4f} RMSE_top={rt:.4f}"
            )

    res = pd.DataFrame(rows).sort_values("feature")
    out_csv = out_dir / f"probe_{dnn_branch_name}_{model_name}.csv"
    res.to_csv(out_csv, index=False)

    if logger:
        logger.info(f"[Probe/{dnn_branch_name}/{model_name}] saved: {out_csv}")

    return out_csv
