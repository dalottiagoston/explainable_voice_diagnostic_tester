from sklearn.svm import SVC

def make_estimator(): return SVC(probability=True, random_state=42)
