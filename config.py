# voice_diagnosis_tester/config.py

from pathlib import Path

# ----------------------------------
# DATA / BEMENET
# ----------------------------------
DATA = {
    "patient_dir": Path("./data/patient_audio"),
    "healthy_dir": Path("./data/healthy_audio"),
    "audio_exts": (".wav", ".flac", ".mp3", ".m4a"),
    "csv_manifest": None,              # ha manifestet használsz, ide tedd az útvonalat
    "regression_targets_csv": None,    # regressziós módnál itt a célérték CSV
    "target_sr": 16000,
    "max_duration": None,
}

# ----------------------------------
# FELADAT: OSZTÁLYOZÁS / REGRESSZIÓ + CV
# ----------------------------------
TASK = {
    "mode": "classification",     # most kifejezetten osztályozás
    "outer_folds": 40,            # külső CV: 40-fold
    "inner_folds": 5,             # belső grid search: 5-fold
    "decision_threshold": 0.5,
    "outer_strategy": "loo",    # kfold, nem LOO
}

# ----------------------------------
# MELY BRANCHEK FUTNAK
# ----------------------------------
RUNS = {
    # Feature branch-ek – MIND ON
    "handcrafted": True,    # eGeMAPS
    "xvector": True,
    "ecapa": True,
    "resnet": True,
    "wavlm_large": True,    # Hugging Face WavLM-large DNN embedding
    "e2e_cnn": False,        # end-to-end CNN (nem tabuláris, de külön fut)

    # SHAP / LIME a tabuláris ML ágakhoz
    # Minden tabuláris branchre bekapcsolva
    "shap_on": ["handcrafted", "xvector", "ecapa", "resnet", "wavlm_large"],
    "lime_on": ["handcrafted", "xvector", "ecapa", "resnet", "wavlm_large"],

    # SHAP viselkedés:
    # - ha True: MINDEN ML modellre fut SHAP az adott branch-ben (svm, logreg, rf, xgb, mlp)
    "shap_for_all_models": True,

    # PROBE az összes DNN embedding vonalra (xvector, ecapa, resnet, wavlm_large)
    # main.py-ban: minden SHAP-top-k listára lefut a probe → "mindenre"
    "probe_on": ["xvector", "ecapa", "resnet", "wavlm_large"],

    # SHAP alapján minimum feature-szám a probe-hoz (top-k vs 95% logikát a shap_explain.py kezeli)
    "probe_top_k": 64,
}

# ----------------------------------
# MODELL RÁCSOK – „BEST PRACTICE” KIS MINTÁRA
# (komoly, de még ésszerű rács nested CV-hez)
# ----------------------------------
GRIDS = {
    # ---- SVM CLASSIFIER (RBF) ----
    "svm_clf": {
        "C": [0.01, 0.1, 1.0, 10.0, 100.0],
        "kernel": ["rbf"],
        "gamma": ["scale", "auto"],
    },

    # ---- LOGISTIC REGRESSION ----
    "logreg_clf": {
        "C": [0.01, 0.1, 1.0, 10.0, 100.0],
        "penalty": ["l2"],
        "solver": ["liblinear"],
    },

    # ---- RANDOM FOREST CLASSIFIER ----
    "rf_clf": {
        "n_estimators": [200, 500, 800],
        "max_depth": [None, 5, 10, 20],
        "min_samples_split": [2, 4],
        "min_samples_leaf": [1, 2, 4],
    },

    # ---- XGBOOST CLASSIFIER ----
    "xgb_clf": {
        "n_estimators": [200, 400],
        "max_depth": [3, 4, 5],
        "learning_rate": [0.03, 0.05, 0.1],
        "subsample": [0.8, 1.0],
        "colsample_bytree": [0.8, 1.0],
    },

    # ---- GMM CLASSIFIER ----
    # KIFEJEZETTEN KIKAPCSOLVA
    "gmm_clf": None,

    # ---- MLP CLASSIFIER ----
    "mlp_clf": {
        "hidden_layer_sizes": [
            (64,),
            (128,),
            (128, 64),
        ],
        "alpha": [0.0001, 0.001, 0.01],
        "max_iter": [800],
    },

    # ---- SVR REGRESSION ----
    # (most nem használod, de meghagyom komplettség kedvéért)
    "svr_reg": {
        "C": [0.01, 0.1, 1.0, 10.0],
        "kernel": ["rbf"],
        "gamma": ["scale", "auto"],
    },

    "ridge_reg": {
        "alpha": [0.01, 0.1, 1.0, 10.0, 100.0],
    },

    "rf_reg": {
        "n_estimators": [200, 500, 800],
        "max_depth": [None, 5, 10, 20],
        "min_samples_split": [2, 4],
        "min_samples_leaf": [1, 2, 4],
    },

    "xgb_reg": {
        "n_estimators": [200, 400],
        "max_depth": [3, 4, 5],
        "learning_rate": [0.03, 0.05, 0.1],
        "subsample": [0.8, 1.0],
        "colsample_bytree": [0.8, 1.0],
    },

    "mlp_reg": {
        "hidden_layer_sizes": [
            (64,),
            (128,),
            (128, 64),
        ],
        "alpha": [0.0001, 0.001, 0.01],
        "max_iter": [500],
    },
}

# ----------------------------------
# E2E CNN PARAMÉTEREK
# ----------------------------------
E2E = {
    "epochs": 30,
    "batch_size": 8,
    "learning_rate": 1e-3,
    "num_mels": 64,
    "spec_augment": True,
    "early_stop_patience": 5,
    "device": "auto",
}

# ----------------------------------
# LOGGING
# ----------------------------------
LOG = {
    "level": "INFO",
    "dir": Path("./outputs/logs"),
    "file": "run.log",
}

# ----------------------------------
# KIMENETI KÖNYVTÁRAK
# ----------------------------------
OUT = {
    "dir": Path("./outputs"),
    "save_models": True,
    "save_features": True,
    "save_explanations": True,
    "predictions_dir": Path("./outputs/preds"),
    "features_dir": Path("./outputs/features"),
    "evals_dir": Path("./outputs/evals"),
    "probe_dir": Path("./outputs/probe"),
}

# ----------------------------------
# PREPROCESSING
# ----------------------------------
PREPROCESS = {
    "impute": "median",
    "zscore": True,
    "pca_components": None,
}

# ----------------------------------
# FEATURE SZELEKCIÓ (DNN-ekre)
# ----------------------------------
FEATURE_SELECT = {
    "dnn_corr_enable": True,
    "dnn_corr_top_k": 100,
}
