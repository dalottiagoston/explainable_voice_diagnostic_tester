
import numpy as np
from sklearn.metrics import confusion_matrix, accuracy_score, f1_score, mean_squared_error, mean_absolute_error
def cls_metrics(y_true, y_pred_bin, y_proba=None):
    acc = accuracy_score(y_true, y_pred_bin); tn, fp, fn, tp = confusion_matrix(y_true, y_pred_bin, labels=[0,1]).ravel()
    sens = tp/(tp+fn+1e-12); spec = tn/(tn+fp+1e-12); f1 = f1_score(y_true, y_pred_bin); out={"accuracy":acc,"sensitivity":sens,"specificity":spec,"f1":f1}
    if y_proba is not None:
        try: from sklearn.metrics import roc_auc_score; out["auc"]=roc_auc_score(y_true,y_proba)
        except Exception: out["auc"]=float("nan")
    return out
def reg_metrics(y_true, y_pred):
    rmse = mean_squared_error(y_true, y_pred, squared=False); mae=mean_absolute_error(y_true,y_pred); return {"rmse":rmse,"mae":mae}
