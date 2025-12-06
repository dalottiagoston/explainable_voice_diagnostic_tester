
from pathlib import Path
def run_lime(model, X, y, feature_names=None, out_dir: Path = Path("./outputs/lime"), title="model", logger=None):
    try: from lime.lime_tabular import LimeTabularExplainer
    except Exception: raise ImportError("lime not installed. `pip install lime`")
    import numpy as np
    out_dir.mkdir(parents=True, exist_ok=True)
    if logger: logger.info(f"Running LIME for {title} on {X.shape}")
    explainer=LimeTabularExplainer(X, feature_names=feature_names, class_names=["healthy","patient"], discretize_continuous=True)
    idxs=np.random.choice(len(X), size=min(10,len(X)), replace=False); html_paths=[]
    for i in idxs:
        try:
            exp=explainer.explain_instance(X[i], model.predict_proba, num_features=min(10,X.shape[1]))
            out=out_dir / f"{title}_lime_{i}.html"; exp.save_to_file(out); html_paths.append(out)
        except Exception as e:
            if logger: logger.warning(f"LIME failed on idx {i}: {e}")
    if logger: logger.info(f"LIME saved {len(html_paths)} explanations to {out_dir}")
    return html_paths
