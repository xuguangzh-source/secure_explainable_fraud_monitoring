import sys
sys.path.append('src')
from data_generator import generate
from baseline import train
from anomaly_model import FraudRiskModel
from evaluation import evaluate

df=generate()
X=df[['amount','velocity','device']]; y=df.fraud
b=train(X,y)
print('baseline',evaluate(y,b.predict_proba(X)[:,1],b.predict(X)))
m=FraudRiskModel().fit(X,y)
s=m.score(X)
print('improved',evaluate(y,s,(s>0.5).astype(int)))
