from src.jev_model import *
from src.prompt import prompt, prompt_harry, prompt_kbase
import pandas as pd
from sklearn.metrics import accuracy_score, recall_score, f1_score, roc_auc_score, precision_score
import time
from src.frida_jev import Frida


th = 0.2
d3 = OllamaJev()
kev = OllamaJev()
tev = OllamaJev()
d3x4b = OllamaJev()
frida = Frida()

df = pd.read_csv('data/rag_data.csv')
results = pd.DataFrame(
    {
        'model':     [],
        'accuracy':  [],
        'recall':    [],
        'f1':        [],
        'rocauc':    [],
        'precision': [],
        'avg_t':     []
    }
)

models = [
    d3.install('d3:2b'),
    kev.install('kev:4b-q4_K_M'),
    tev.install('tev1:latest'),
    d3x4b.install('d3:4b'),
]

for model in models:
    print(model.model)
    tmp = pd.DataFrame({'ytrue': [], 'ypred': [], 'prob': [], 'ts': []})
    for i, data in df.iterrows():
        t1 = time.time()
        query = data['query']
        label = data['label']
        response = model.ask({'state': {'state':prompt_kbase}, 'questions': {
            'q': {
                'type': 'noul',
                'instructions': f'Может ли база знаний содержать ответ на заданный вопрос: `{query}`'
            }
        }})
        prob = response['q']['noul']
        pred = int(prob >= th)
        
        tmp.loc[i] = [label, pred, prob, time.time() - t1]
        
        if (not i % 10) and i > 0:
            print(i, ' / ', len(df))
    
    acc = accuracy_score(tmp['ytrue'], tmp['ypred'])
    rcl = recall_score(tmp['ytrue'], tmp['ypred'])
    f1 = f1_score(tmp['ytrue'], tmp['ypred'])
    roc = roc_auc_score(tmp['ytrue'], tmp['prob'])
    prs = precision_score(tmp['ytrue'], tmp['ypred'])
    
    avgt = tmp['ts'].loc[1:].mean()
    tmp.to_csv(f'tmp/{model.model}.csv')
    results.loc[len(results)] = [model.model, acc, rcl,f1,roc,prs,avgt]
    del model
results.to_csv('results_kbase.csv', index=False)
