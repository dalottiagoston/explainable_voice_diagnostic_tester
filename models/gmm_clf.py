from sklearn.mixture import GaussianMixture
import numpy as np
class SupervisedGMM:
    def __init__(self,n_components=2,random_state=42):
        self.g0=GaussianMixture(n_components=n_components, covariance_type='full', random_state=random_state)
        self.g1=GaussianMixture(n_components=n_components, covariance_type='full', random_state=random_state)
    def fit(self,X,y): self.g0.fit(X[y==0]); self.g1.fit(X[y==1]); return self
    def predict_proba(self,X):
        p0=np.exp(self.g0.score_samples(X)); p1=np.exp(self.g1.score_samples(X)); s=p0+p1+1e-12
        return np.vstack([p0/s,p1/s]).T
    def predict(self,X): return (self.predict_proba(X)[:,1]>=0.5).astype(int)

def make_estimator(n_components=2): return SupervisedGMM(n_components=n_components)
