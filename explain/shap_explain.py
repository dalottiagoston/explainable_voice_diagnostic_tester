from pathlib import Path
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  


def _unwrap_estimator(model):
    est = getattr(model, "named_steps", {}).get("est", None)
    if est is not None:
        return est
    steps = getattr(model, "steps", None)
    if steps and len(steps) > 0:
        return steps[-1][1]
    return model


def _is_tree_model(model) -> bool:
    try:
        from xgboost import XGBClassifier, XGBRegressor  # type: ignore
    except Exception:  # pragma: no cover
        XGBClassifier = XGBRegressor = object
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

    est = _unwrap_estimator(model)
    return isinstance(
        est,
        (RandomForestClassifier, RandomForestRegressor, XGBClassifier, XGBRegressor),
    )


def _is_linear_model(model) -> bool:
    from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge

    est = _unwrap_estimator(model)
    return isinstance(est, (LogisticRegression, LinearRegression, Ridge))


def _to_2d(values: np.ndarray) -> np.ndarray:
    # list-of-arrays eset (pl. TreeExplainer multi-class)
    if isinstance(values, list):
        arrs = [np.asarray(v, float) for v in values]
        if len(arrs) == 0:
            return np.zeros((0, 0), float)
        if len(arrs) == 1:
            return arrs[0]
        # bináris: pozitív osztály (index 1) – SHAP-ban tipikus
        if len(arrs) == 2:
            return arrs[1]
        # általános: átlagoljuk az osztályok abszolút értékét
        stacked = np.stack(arrs, axis=0)  # (C, N, F)
        return stacked.mean(axis=0)

    v = np.asarray(values, float)
    if v.ndim == 2:
        return v
    if v.ndim == 3:
        # (C, N, F) vagy (N, F, K) → első tengely mentén átlag
        return v.mean(axis=0)
    # egyéb eset: lapítsuk 2D-re (N, F)
    if v.ndim == 1:
        return v[None, :]
    v_flat = v.reshape(v.shape[0], -1)
    return v_flat


def run_shap(
    model,
    X,
    feature_names=None,
    out_dir: Path = Path("./outputs/shap"),
    title: str = "model",
    top_k: int | None = None,
    logger=None,
):
    try:
        import shap  # type: ignore
    except Exception as e:  # pragma: no cover
        raise ImportError("shap not installed. `pip install shap`") from e

    out_dir.mkdir(parents=True, exist_ok=True)
    X = np.asarray(X, float)

    if logger:
        logger.info(f"Running SHAP for {title} on {X.shape}")

    values = None

    # --- fő explainer ág: tree / linear / kernel ---
    try:
        if _is_tree_model(model):
            if logger:
                logger.info("SHAP: TreeExplainer")
            est = _unwrap_estimator(model)
            explainer = shap.TreeExplainer(est)
            sv = explainer(X)
            values = sv.values
        elif _is_linear_model(model):
            if logger:
                logger.info("SHAP: LinearExplainer")
            est = _unwrap_estimator(model)
            # új API: feature_perturbation paraméter nélkül használjuk, hogy verziófüggetlen legyen
            explainer = shap.LinearExplainer(est, X)
            values = explainer.shap_values(X)
        else:
            if logger:
                logger.info("SHAP: KernelExplainer (model-agnostic)")
            # Lassulás elkerülése: háttérként k-means összefoglalót használunk, max 100 ponttal
            background_size = min(100, X.shape[0])
            bg = shap.kmeans(X, background_size)
            explainer = shap.KernelExplainer(model.predict, bg)
            values = explainer.shap_values(X)
    except Exception as e:
        if logger:
            logger.warning(f"SHAP main explainer failed: {e}")
        # fallback: generikus Explainer (Permutation / stb.)
        try:
            explainer = shap.Explainer(model, X)
            sv = explainer(X)
            values = sv.values
        except Exception as e2:
            if logger:
                logger.warning(f"SHAP fallback via Explainer failed: {e2}")
            # végső fallback: adjunk zéró-mátrixot, hogy a pipeline ne haljon el
            values = np.zeros_like(X)

    # SHAP értékek egységesítése (N, F) alakra
    values = _to_2d(values)

    # nyers értékek mentése
    np.save(out_dir / f"{title}_shap_values.npy", values)

    if feature_names is not None and top_k is not None and top_k > 0:
        feature_names = list(feature_names)
        if len(feature_names) != values.shape[1]:
            # Ha mégis eltérés lenne, próbáljuk a rövidebbikhez igazítani
            min_len = min(len(feature_names), values.shape[1])
            feature_names = feature_names[:min_len]
            values = values[:, :min_len]

        mean_abs = np.abs(values).mean(axis=0)  # [n_features]
        if mean_abs.sum() > 0:
            imp = mean_abs / (mean_abs.sum() + 1e-12)
        else:
            imp = mean_abs

        order = np.argsort(-imp)  # csökkenő sorrend
        cum = np.cumsum(imp[order])

        thr = 0.95
        mask = cum <= thr
        idx = order[mask]

        if idx.size < top_k:
            idx = order[:top_k]

        top_features = [str(feature_names[i]) for i in idx]
        top_path = out_dir / f"{title}_top_{top_k}.txt"
        Path(top_path).write_text("\n".join(top_features), encoding="utf-8")

    try:
        if feature_names is None:
            feature_names_plot = [f"f{i}" for i in range(values.shape[1])]
            values_plot = values
            X_plot = X
        else:
            # Ha a fenti igazítás lerövidítette a feature_neveket, itt is használjuk azt
            if len(feature_names) != values.shape[1]:
                min_len = min(len(feature_names), values.shape[1])
                feature_names_plot = list(feature_names)[:min_len]
                values_plot = values[:, :min_len]
                X_plot = X[:, :min_len]
            else:
                feature_names_plot = list(feature_names)
                values_plot = values
                X_plot = X

        # Beeswarm summary
        plt.figure(figsize=(10, 6))
        import shap as _shap_local  # lokális import, hogy a linter se szóljon

        _shap_local.summary_plot(
            values_plot,
            X_plot,
            feature_names=feature_names_plot,
            show=False,
        )
        plt.tight_layout()
        plt.savefig(out_dir / f"{title}_summary.png", dpi=150)
        plt.close()

        # Bar plot a globális fontosságokról
        plt.figure(figsize=(10, 6))
        _shap_local.summary_plot(
            values_plot,
            X_plot,
            feature_names=feature_names_plot,
            plot_type="bar",  # type: ignore[arg-type]
            show=False,
        )
        plt.tight_layout()
        plt.savefig(out_dir / f"{title}_bar.png", dpi=150)
        plt.close()
    except Exception as e:
        if logger:
            logger.warning(f"SHAP plotting failed (non-fatal): {e}")

    return values
