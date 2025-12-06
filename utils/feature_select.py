import numpy as np


def corr_select_top_k(
    X,
    y,
    feature_names=None,
    top_k: int = 100,
    logger=None,
):

    X = np.asarray(X, float)
    y = np.asarray(y, float)

    n_samples, n_features = X.shape

    corrs = np.zeros(n_features, dtype=float)

    # abs(Pearson-korreláció) minden feature-re
    for j in range(n_features):
        xj = X[:, j]
        if np.allclose(xj, xj[0]):
            corrs[j] = 0.0
            continue
        try:
            c = np.corrcoef(xj, y)[0, 1]
        except Exception:
            c = 0.0
        if not np.isfinite(c):
            c = 0.0
        corrs[j] = abs(float(c))

    # csökkenő |corr| szerinti sorrend
    order = np.argsort(-corrs)

    # ha top_k nincs megadva vagy túl nagy, akkor minden feature marad
    if top_k is None or top_k <= 0 or top_k >= n_features:
        keep_idx = order  # mindent megtartunk, csak rendezve
        if logger:
            logger.info(
                f"Corr-preselect: top_k={top_k} -> keeping ALL {n_features} features "
                f"(no dimensionality reduction)."
            )
    else:
        keep_idx = np.sort(order[:top_k])
        if logger:
            max_r = float(corrs[order[0]]) if n_features > 0 else 0.0
            logger.info(
                f"Corr-preselect: keeping top {len(keep_idx)}/{n_features} features "
                f"(max |r|={max_r:.4f})"
            )

    X_sel = X[:, keep_idx]
    if feature_names is not None:
        feature_sel = [feature_names[i] for i in keep_idx]
    else:
        feature_sel = None

    return X_sel, feature_sel, corrs, order, keep_idx
