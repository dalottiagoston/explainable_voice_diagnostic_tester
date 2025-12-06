from xgboost import XGBClassifier

def make_estimator(): return XGBClassifier(objective='binary:logistic', eval_metric='logloss', tree_method='hist', n_jobs=-1, random_state=42)
