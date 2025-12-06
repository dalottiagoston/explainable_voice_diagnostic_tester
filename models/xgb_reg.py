from xgboost import XGBRegressor

def make_estimator(): return XGBRegressor(objective='reg:squarederror', tree_method='hist', n_jobs=-1, random_state=42)
