
from sklearn.model_selection import StratifiedKFold, KFold, GridSearchCV, LeaveOneOut
from sklearn.pipeline import Pipeline
import numpy as np
def _outer_splits_cls(y, strategy="kfold", n_splits=5, random_state=42):
    if strategy=="loo": return list(LeaveOneOut().split(np.zeros_like(y), y))
    return list(StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state).split(np.zeros_like(y), y))
def _outer_splits_reg(y, strategy="kfold", n_splits=5, random_state=42):
    if strategy=="loo": return list(LeaveOneOut().split(np.zeros_like(y), y))
    return list(KFold(n_splits=n_splits, shuffle=True, random_state=random_state).split(np.zeros_like(y), y))
def nested_cv_classification(estimator, param_grid, X, y, outer_folds=5, inner_folds=3, scoring="f1", outer_strategy="kfold", random_state=42, n_jobs=-1, logger=None):
    outer = _outer_splits_cls(y, strategy=outer_strategy, n_splits=outer_folds, random_state=random_state)
    y_pred = np.zeros_like(y, dtype=int); y_proba = np.zeros_like(y, dtype=float); best_params_list=[]
    for fold,(tr,te) in enumerate(outer,1):
        pipe = Pipeline([("est", estimator)])
        gs = GridSearchCV(pipe, param_grid={"est__"+k: v for k,v in param_grid.items()}, cv=inner_folds, scoring=scoring, n_jobs=n_jobs)
        gs.fit(X[tr], y[tr]); 
        if logger: logger.info(f"[Nested/CLS] outer fold {fold}: best params: {gs.best_params_}"); best_params_list.append(gs.best_params_)
        try: y_proba[te]=gs.predict_proba(X[te])[:,1]; y_pred[te]=(y_proba[te]>=0.5).astype(int)
        except Exception: y_pred[te]=gs.predict(X[te]); y_proba[te]=y_pred[te]
    from collections import Counter; freq=Counter(map(tuple,[sorted(d.items()) for d in best_params_list]))
    best_params=dict(next(iter(sorted(freq, key=freq.get, reverse=True))))
    final_pipe = Pipeline([("est", estimator.set_params(**{k.replace("est__", ""): v for k,v in best_params.items()}))]); final_pipe.fit(X,y)
    return y_pred, y_proba, final_pipe, best_params
def nested_cv_regression(estimator, param_grid, X, y, outer_folds=5, inner_folds=3, scoring="neg_root_mean_squared_error", outer_strategy="kfold", random_state=42, n_jobs=-1, logger=None):
    outer = _outer_splits_reg(y, strategy=outer_strategy, n_splits=outer_folds, random_state=random_state)
    y_pred = np.zeros_like(y, dtype=float); best_params_list=[]
    for fold,(tr,te) in enumerate(outer,1):
        pipe = Pipeline([("est", estimator)]); 
        gs = GridSearchCV(pipe, param_grid={"est__"+k: v for k,v in param_grid.items()}, cv=inner_folds, scoring=scoring, n_jobs=n_jobs)
        gs.fit(X[tr], y[tr]); 
        if logger: logger.info(f"[Nested/REG] outer fold {fold}: best params: {gs.best_params_}"); best_params_list.append(gs.best_params_)
        y_pred[te]=gs.predict(X[te])
    from collections import Counter; freq=Counter(map(tuple,[sorted(d.items()) for d in best_params_list]))
    best_params=dict(next(iter(sorted(freq, key=freq.get, reverse=True))))
    final_pipe = Pipeline([("est", estimator.set_params(**{k.replace("est__", ""): v for k,v in best_params.items()}))]); final_pipe.fit(X,y)
    return y_pred, final_pipe, best_params
