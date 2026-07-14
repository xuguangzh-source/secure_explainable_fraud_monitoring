from sklearn.metrics import roc_auc_score,f1_score

def evaluate(y,s,p):
    return {'auc':roc_auc_score(y,s),'f1':f1_score(y,p)}
