from sklearn.ensemble import RandomForestClassifier, IsolationForest
import numpy as np

class FraudRiskModel:
    def __init__(self):
        self.clf=RandomForestClassifier(n_estimators=80,class_weight='balanced',random_state=1)
        self.iso=IsolationForest(random_state=1)
    def fit(self,X,y):
        self.clf.fit(X,y); self.iso.fit(X); return self
    def score(self,X):
        p=self.clf.predict_proba(X)[:,1]
        a=-self.iso.decision_function(X)
        a=(a-a.min())/(a.max()-a.min()+1e-8)
        return .7*p+.3*a
