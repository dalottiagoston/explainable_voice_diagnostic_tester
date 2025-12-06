import numpy as np
import pandas as pd
from pathlib import Path

import config
from utils.logger import setup_logger
from utils.data import load_manifest
from utils.metrics import cls_metrics, reg_metrics
from utils.targets import load_regression_targets
from utils.device import pick_device
from utils.preprocess import preprocess_features
from utils.feature_select import corr_select_top_k

from extractors import egemaps, xvector, ecapa, resnet, wavlm_large
from models.nested import nested_cv_classification, nested_cv_regression
from models import svm_clf, logreg_clf, rf_clf, xgb_clf, gmm_clf, mlp_clf
from models import svr_reg, ridge as ridge_reg, rf_reg, xgb_reg, mlp_reg

from explain.shap_explain import run_shap
from explain.lime_explain import run_lime
from explain.probe_info_increase import run_probe


# ---------------------------------------------------------
# Helperk
# ---------------------------------------------------------
def ensure_dirs(*paths):
    for p in paths:
        Path(p).mkdir(parents=True, exist_ok=True)


def save_predictions_csv(
    branch,
    model_name,
    ids,
    y_true,
    y_pred,
    y_proba=None,
    out_dir=Path("./outputs/preds"),
):
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame({"ID": ids, "y_true": y_true, "y_pred": y_pred})
    if y_proba is not None:
        df["y_proba"] = y_proba
    path = out_dir / f"{branch}_{model_name}_preds.csv"
    df.to_csv(path, index=False)
    return path


def save_eval(branch, model_name, metrics: dict, out_dir=Path("./outputs/evals")):
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame([metrics])
    path = out_dir / f"{branch}_{model_name}_eval.csv"
    df.to_csv(path, index=False)
    return path


# ---------------------------------------------------------
# Tabuláris branch futtató (handcrafted, xvector, ecapa, resnet, wavlm_large)
# ---------------------------------------------------------
def run_branch_tabular(logger, branch_name, X, y, ids, feature_names, task_mode):
    grids = config.GRIDS
    results: dict[str, dict] = {}

    # ----------------- KLASSZIFIKÁCIÓ -----------------
    if task_mode == "classification":
        models = []

        if grids.get("svm_clf"):
            models.append(("svm", svm_clf.make_estimator(), grids["svm_clf"]))
        if grids.get("logreg_clf"):
            models.append(("logreg", logreg_clf.make_estimator(), grids["logreg_clf"]))
        if grids.get("rf_clf"):
            models.append(("rf", rf_clf.make_estimator(), grids["rf_clf"]))
        if grids.get("xgb_clf"):
            models.append(("xgb", xgb_clf.make_estimator(), grids["xgb_clf"]))
        if grids.get("mlp_clf"):
            models.append(("mlp", mlp_clf.make_estimator(), grids["mlp_clf"]))

        # GMM: külön kezelve
        if grids.get("gmm_clf"):
            from models.gmm_clf import make_estimator

            for k in grids["gmm_clf"].get("n_components", [2]):
                models.append((f"gmm_k{k}", make_estimator(n_components=k), {}))

        for mname, est, grid in models:
            logger.info(f"[{branch_name}] Nested CV - model={mname}")

            # GMM: nincs nested gridsearch
            if mname.startswith("gmm"):
                from sklearn.model_selection import StratifiedKFold, LeaveOneOut

                if config.TASK.get("outer_strategy", "kfold") == "loo":
                    outer = LeaveOneOut().split(X, y)
                else:
                    outer = StratifiedKFold(
                        n_splits=config.TASK["outer_folds"],
                        shuffle=True,
                        random_state=42,
                    ).split(X, y)

                y_pred = np.zeros_like(y, int)
                y_proba = np.zeros_like(y, float)

                for tr, te in outer.split(X, y):
                    est.fit(X[tr], y[tr])
                    p = est.predict_proba(X[te])[:, 1]
                    y_proba[te] = p
                    y_pred[te] = (p >= config.TASK["decision_threshold"]).astype(int)

                est_final = est.fit(X, y)
                preds_path = save_predictions_csv(
                    branch_name,
                    mname,
                    ids,
                    y,
                    y_pred,
                    y_proba,
                    out_dir=config.OUT["predictions_dir"],
                )
                met = cls_metrics(y, y_pred, y_proba)
                eval_path = save_eval(
                    branch_name,
                    mname,
                    met,
                    out_dir=config.OUT["evals_dir"],
                )
                logger.info(
                    f"[{branch_name}/{mname}] eval={met} | "
                    f"preds={preds_path} | eval_csv={eval_path}"
                )
                results[mname] = {
                    "eval": met,
                    "estimator": est_final,
                    "X_for_xai": X,
                }
            else:
                # Normál nested CV sklearn GridSearch-csel
                y_pred, y_proba, model_final, best_params = (
                    nested_cv_classification(
                        est,
                        grid,
                        X,
                        y,
                        outer_folds=config.TASK["outer_folds"],
                        inner_folds=config.TASK["inner_folds"],
                        scoring="f1",
                        outer_strategy=config.TASK.get("outer_strategy", "kfold"),
                        logger=logger,
                    )
                )
                preds_path = save_predictions_csv(
                    branch_name,
                    mname,
                    ids,
                    y,
                    y_pred,
                    y_proba,
                    out_dir=config.OUT["predictions_dir"],
                )
                met = cls_metrics(y, y_pred, y_proba)
                eval_path = save_eval(
                    branch_name,
                    mname,
                    met,
                    out_dir=config.OUT["evals_dir"],
                )
                logger.info(
                    f"[{branch_name}/{mname}] best={best_params} | "
                    f"eval={met} | preds={preds_path} | eval_csv={eval_path}"
                )
                results[mname] = {
                    "eval": met,
                    "estimator": model_final,
                    "X_for_xai": X,
                }

    # ----------------- REGRESSZIÓ -----------------
    else:
        models = []

        if grids.get("svr_reg"):
            models.append(("svr_reg", svr_reg.make_estimator(), grids["svr_reg"]))
        if grids.get("ridge_reg"):
            models.append(("ridge", ridge_reg.make_estimator(), grids["ridge_reg"]))
        if grids.get("rf_reg"):
            models.append(("rf_reg", rf_reg.make_estimator(), grids["rf_reg"]))
        if grids.get("xgb_reg"):
            models.append(("xgb_reg", xgb_reg.make_estimator(), grids["xgb_reg"]))
        if grids.get("mlp_reg"):
            models.append(("mlp_reg", mlp_reg.make_estimator(), grids["mlp_reg"]))

        for mname, est, grid in models:
            logger.info(f"[{branch_name}] Nested CV - model={mname}")
            y_pred, model_final, best_params = nested_cv_regression(
                est,
                grid,
                X,
                y,
                outer_folds=config.TASK["outer_folds"],
                inner_folds=config.TASK["inner_folds"],
                scoring="neg_root_mean_squared_error",
                outer_strategy=config.TASK.get("outer_strategy", "kfold"),
                logger=logger,
            )
            preds_path = save_predictions_csv(
                branch_name,
                mname,
                ids,
                y,
                y_pred,
                out_dir=config.OUT["predictions_dir"],
            )
            met = reg_metrics(y, y_pred)
            eval_path = save_eval(
                branch_name,
                mname,
                met,
                out_dir=config.OUT["evals_dir"],
            )
            logger.info(
                f"[{branch_name}/{mname}] best={best_params} | "
                f"eval={met} | preds={preds_path} | eval_csv={eval_path}"
            )
            results[mname] = {
                "eval": met,
                "estimator": model_final,
                "X_for_xai": X,
            }

    # ----------------- SHAP / LIME -----------------
    if branch_name in config.RUNS.get("shap_on", []):
        try:
            if results:
                top_k = config.RUNS.get("probe_top_k", None)
                # v4/v5: opcionálisan MINDEN modellre lefuttatjuk a SHAP-ot
                if config.RUNS.get("shap_for_all_models", True):
                    for mname, any_res in results.items():
                        run_shap(
                            any_res["estimator"],
                            any_res["X_for_xai"],
                            feature_names=feature_names,
                            out_dir=config.OUT["dir"] / "shap",
                            title=f"{branch_name}_{mname}",
                            top_k=top_k,
                            logger=logger,
                        )
                else:
                    any_name, any_res = next(iter(results.items()))
                    run_shap(
                        any_res["estimator"],
                        any_res["X_for_xai"],
                        feature_names=feature_names,
                        out_dir=config.OUT["dir"] / "shap",
                        title=f"{branch_name}_{any_name}",
                        top_k=top_k,
                        logger=logger,
                    )
        except Exception as e:
            logger.warning(f"SHAP failed on branch {branch_name}: {e}")

    if branch_name in config.RUNS.get("lime_on", []):
        try:
            if results and config.TASK["mode"] == "classification":
                any_name, any_res = next(iter(results.items()))
                run_lime(
                    any_res["estimator"],
                    any_res["X_for_xai"],
                    y,
                    feature_names=feature_names,
                    out_dir=config.OUT["dir"] / "lime",
                    title=f"{branch_name}_{any_name}",
                    logger=logger,
                )
        except Exception as e:
            logger.warning(f"LIME failed on branch {branch_name}: {e}")

    return results


# ---------------------------------------------------------
# main()
# ---------------------------------------------------------
def main():
    logger = setup_logger(config.LOG["level"], config.LOG["dir"], config.LOG["file"])
    ensure_dirs(
        config.OUT["dir"],
        config.OUT["predictions_dir"],
        config.OUT["features_dir"],
        config.OUT["evals_dir"],
        config.OUT["probe_dir"],
    )

    device = pick_device(config.E2E.get("device", "auto"))
    logger.info(f"Selected device: {device}")

    # ----------------- MANIFEST & TARGET -----------------
    items = load_manifest(
        config.DATA["patient_dir"],
        config.DATA["healthy_dir"],
        audio_exts=config.DATA["audio_exts"],
        csv_manifest=config.DATA["csv_manifest"],
    )
    if len(items) == 0:
        logger.error("No audio files found. Check config.DATA paths or csv_manifest.")
        return

    paths, clf_labels = zip(*items)
    ids = [Path(p).name for p in paths]

    if config.TASK["mode"] == "regression":
        if not config.DATA["regression_targets_csv"]:
            logger.error("Regression mode requires DATA['regression_targets_csv'].")
            return
        target_map = load_regression_targets(Path(config.DATA["regression_targets_csv"]))
        y = np.array([target_map.get(Path(p).name, np.nan) for p in paths], float)
        if np.isnan(y).any():
            logger.error(
                f"Regression targets missing for {int(np.isnan(y).sum())} files."
            )
            return
    else:
        y = np.array(clf_labels, int)

    # =====================================================
    # 1) eGeMAPS (handcrafted)
    # =====================================================
    eg_csv = config.OUT["features_dir"] / "egemaps.csv"
    if config.RUNS.get("handcrafted", False):
        try:
            X_e, names_e = egemaps.extract(
                list(paths),
                sr=config.DATA["target_sr"],
                save_csv=eg_csv,
                logger=logger,
            )
            X_e_proc, _ = preprocess_features(
                X_e, cfg=getattr(config, "PREPROCESS", None), logger=logger
            )
            _ = run_branch_tabular(
                logger,
                "handcrafted",
                X_e_proc,
                y,
                ids,
                names_e,
                config.TASK["mode"],
            )
        except Exception as e:
            logger.error(f"Handcrafted branch failed: {e}")
            names_e = None
    else:
        names_e = None

    # =====================================================
    # 2) DNN feature-extraktorok: xvector / ecapa / resnet / wavlm_large
    # =====================================================
    dnn_csv_paths = {}

    def run_dnn(branch, fn):
        csvp = config.OUT["features_dir"] / f"{branch}.csv"
        try:
            # nyers DNN jellemzők
            X_raw, names = fn(
                list(paths),
                device=device,
                target_sr=config.DATA["target_sr"],
                save_csv=csvp,
                logger=logger,
            )
            # általános előfeldolgozás (impute, zscore, PCA)
            X_proc, names_proc = preprocess_features(
                X_raw,
                feature_names=names,
                cfg=getattr(config, "PREPROCESS", None),
                logger=logger,
            )

            # v4/v5: DNN-specifikus korreláció-alapú előválogatás (osztályozás + regresszió)
            if config.FEATURE_SELECT.get("dnn_corr_enable", True):
                top_k = int(config.FEATURE_SELECT.get("dnn_corr_top_k", 100))
                X_sel, names_sel, corrs, order, keep_idx = corr_select_top_k(
                    X_proc,
                    y,
                    feature_names=names_proc,
                    top_k=top_k,
                    logger=logger,
                )

                # Eredmények mentése CSV-be: teljes rangsor + jelölve, mi lett kiválasztva
                if names_proc is None:
                    feature_labels = [f"f{i}" for i in range(len(corrs))]
                else:
                    feature_labels = list(names_proc)

                selected_mask = np.zeros(len(feature_labels), dtype=bool)
                selected_mask[keep_idx] = True

                # rank: 1 = legnagyobb abs_corr
                ranks = np.empty(len(feature_labels), dtype=int)
                ranks[order] = np.arange(1, len(order) + 1)

                corr_df = pd.DataFrame(
                    {
                        "feature": feature_labels,
                        "abs_corr": corrs,
                        "rank": ranks,
                        "selected": selected_mask,
                    }
                )
                corr_csv = config.OUT["features_dir"] / f"{branch}_corr_select.csv"
                corr_df.to_csv(corr_csv, index=False)
                logger.info(
                    f"Corr-preselect CSV saved for branch '{branch}': {corr_csv}"
                )
            else:
                X_sel, names_sel = X_proc, names_proc

            res = run_branch_tabular(
                logger,
                branch,
                X_sel,
                y,
                ids,
                names_sel,
                config.TASK["mode"],
            )
            dnn_csv_paths[branch] = csvp
            return names_sel, res
        except Exception as e:
            logger.error(f"{branch} branch failed: {e}")
            return None, None

    names_d = {}
    if config.RUNS.get("xvector", False):
        names_d["xvector"], _ = run_dnn("xvector", xvector.extract)
    if config.RUNS.get("ecapa", False):
        names_d["ecapa"], _ = run_dnn("ecapa", ecapa.extract)
    if config.RUNS.get("resnet", False):
        names_d["resnet"], _ = run_dnn("resnet", resnet.extract)
    if config.RUNS.get("wavlm_large", False):
        names_d["wavlm_large"], _ = run_dnn("wavlm_large", wavlm_large.extract)

    # =====================================================
    # 3) Probe (információnövekmény vizsgálat)
    # =====================================================
    if config.RUNS.get("probe_on") and eg_csv.exists():
        for br in config.RUNS["probe_on"]:
            dcsv = dnn_csv_paths.get(br, None)
            if not dcsv or not Path(dcsv).exists():
                logger.warning(f"[Probe] DNN branch '{br}' not available or failed.")
                continue

            shap_dir = config.OUT["dir"] / "shap"
            top_k = config.RUNS.get("probe_top_k", 64)
            cand = sorted(shap_dir.glob(f"{br}_*_top_{top_k}.txt"))
            if not cand:
                logger.warning(
                    f"[Probe/{br}] SHAP top-{top_k} list not found in {shap_dir}"
                )
                continue

            # v4/v5: MINDEN SHAP-top-listára lefuttatjuk a probe-ot
            for shap_path in cand:
                try:
                    run_probe(
                        br,
                        dcsv,
                        eg_csv,
                        shap_path,
                        out_dir=config.OUT["probe_dir"],
                        logger=logger,
                    )
                except Exception as e:
                    logger.warning(f"[Probe/{br}] failed for {shap_path.name}: {e}")

    # =====================================================
    # 4) E2E CNN (train + inference + eval)
    # =====================================================
    if config.RUNS.get("e2e_cnn", False):
        if config.TASK["mode"] != "classification":
            logger.warning(
                "E2E CNN currently only implemented for classification. Skipping."
            )
        else:
            try:
                from e2e.cnn import train as e2e_train, SpeechCNN, _compute_logmels
                import torch
                import torch.nn.functional as F

                # ---- TRAIN ----
                e2e_dir = config.OUT["dir"] / "e2e_cnn"
                model_path = e2e_train(
                    paths=list(paths),
                    labels=y,
                    out_dir=e2e_dir,
                    num_mels=config.E2E.get("num_mels", 64),
                    epochs=config.E2E.get("epochs", 30),
                    batch_size=config.E2E.get("batch_size", 16),
                    lr=config.E2E.get("learning_rate", 1e-3),
                    device=str(device),
                    logger=logger,
                )

                logger.info(f"E2E CNN training finished, model saved at: {model_path}")

                # ---- INFERENCE + EVAL ----
                dev = torch.device(
                    "cuda"
                    if (str(device) == "cuda" and torch.cuda.is_available())
                    else "cpu"
                )

                X_np, y_np = _compute_logmels(
                    paths=list(paths),
                    labels=y,
                    num_mels=config.E2E.get("num_mels", 64),
                    sample_rate=config.DATA["target_sr"],
                    max_frames=None,
                    logger=logger,
                )
                X_t = torch.tensor(X_np, dtype=torch.float32).to(dev)

                n_classes = int(len(np.unique(y_np)))
                model = SpeechCNN(
                    n_mels=config.E2E.get("num_mels", 64),
                    n_classes=n_classes,
                ).to(dev)
                model.load_state_dict(torch.load(str(model_path), map_location=dev))
                model.eval()

                with torch.no_grad():
                    logits = model(X_t)
                    probs = F.softmax(logits, dim=1)
                    if n_classes == 2:
                        probs_pos = probs[:, 1].cpu().numpy()
                    else:
                        # többosztályos fallback: max osztály valószínűsége
                        probs_pos = probs.max(dim=1).values.cpu().numpy()

                y_pred = (
                    probs_pos >= config.TASK["decision_threshold"]
                ).astype(int)

                # ---- CSV mentések ----
                pred_path = config.OUT["predictions_dir"] / "e2e_cnn_preds.csv"
                pred_path.parent.mkdir(parents=True, exist_ok=True)
                df = pd.DataFrame(
                    {
                        "ID": ids,
                        "y_true": y_np,
                        "y_pred": y_pred,
                        "y_proba": probs_pos,
                    }
                )
                df.to_csv(pred_path, index=False)

                eval_metrics = cls_metrics(y_np, y_pred, probs_pos)
                eval_path = config.OUT["evals_dir"] / "e2e_cnn_eval.csv"
                eval_path.parent.mkdir(parents=True, exist_ok=True)
                pd.DataFrame([eval_metrics]).to_csv(eval_path, index=False)

                logger.info(
                    f"[e2e_cnn] eval={eval_metrics} | "
                    f"preds={pred_path} | eval_csv={eval_path}"
                )

            except Exception as e:
                logger.error(f"E2E CNN branch failed: {e}")

    logger.info("Done.")


if __name__ == "__main__":
    main()