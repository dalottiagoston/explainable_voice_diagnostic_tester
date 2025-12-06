
import numpy as np
from sklearn.preprocessing import StandardScaler
def preprocess_features(X, feature_names=None, cfg=None, logger=None):
    Xp = X.copy(); 
    if cfg is None: cfg={"impute":"median","zscore":True,"pca_components":None}
    if cfg.get("impute","median")=="median":
        col_med = np.nanmedian(Xp,axis=0); inds = np.where(np.isnan(Xp)); Xp[inds]=np.take(col_med, inds[1])
        if logger: logger.info("Preprocess: median imputation applied.")
    if cfg.get("zscore",True):
        sc = StandardScaler(); Xp = sc.fit_transform(Xp); 
        if logger: logger.info("Preprocess: z-score normalization applied.")
    if cfg.get("pca_components"):
        try:
            from sklearn.decomposition import PCA; n=int(cfg["pca_components"]); pca=PCA(n_components=n, random_state=42); Xp=pca.fit_transform(Xp)
            if logger: logger.info(f"Preprocess: PCA applied (n_components={n}).")
            if feature_names is not None: feature_names=[f"pca_{i}" for i in range(Xp.shape[1])]
        except Exception as e:
            if logger: logger.warning(f"Preprocess: PCA failed: {e}")
    return Xp, feature_names
