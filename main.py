from src.jev_model import *
from src.prompt import prompt, soft_prompt
from src.prompt_v2 import prompt_v2_strict, prompt_v2, topic_question_v2, answer_question_v2
import pandas as pd
from sklearn.metrics import accuracy_score, recall_score, f1_score, roc_auc_score, precision_score
import time
from src.frida_jev import Frida
import sys

if len(sys.argv) < 3:
    raise Exception('path to dataset and context required')

dataset = sys.argv[1]
context_path = sys.argv[2]

logs = False
if '-l' in sys.argv:
    logs = True

th = 0.1
d3 = OllamaJev()
kev = OllamaJev()
tev = OllamaJev()
d3x4b = OllamaJev()
frida = Frida()

df = pd.read_csv(dataset)
results = pd.DataFrame(
    {
        'model':     [],
        'rocauc':    [],
        'accuracy':  [],
        'recall':    [],
        'f1':        [],
        'precision': [],
        'accuracyx2':  [],
        'recallx2':    [],
        'f1x2':        [],
        'precisionx2': [],
        'accuracyx3':  [],
        'recallx3':    [],
        'f1x3':        [],
        'precisionx3': [],
        'avg_t':     []
    },
    dtype=object,
)

models = [
    d3.install('d3:2b-gpu-4k'),
    tev.install('tev1:latest')
]

with open(context_path, 'r') as f:
    context = f.read()
for model in models:
    print(model.model)
    tmp = pd.DataFrame({'ytrue': [], 'ypred': [], 'prob': [], 'ts': []})
    for i, data in df.iterrows():
        t1 = time.time()
        query = data['query']
        label = data['label']
        response = model.ask({'state': {'state':prompt_v2_strict.format(context=context)}, 'questions': {
            'q': {
                'type': 'noul',
                'instructions': answer_question_v2.format(query=query)
            }
        }})
        prob = response['q']['noul']

        pred10 = int(prob <= th)
        if logs:
            print([label, pred10, prob, time.time() - t1])
        tmp.loc[i] = [label, pred10, prob, time.time() - t1]
        
        if (not i % 10) and i > 0:
            print(i, ' / ', len(df))
    
    roc    = roc_auc_score(tmp['ytrue'], 1 - tmp['prob'])
    
    acc_10 = accuracy_score(tmp['ytrue'], (tmp['prob'] <= th).astype(int))
    rcl_10 = recall_score(tmp['ytrue'],   (tmp['prob'] <= th).astype(int))
    f1__10 = f1_score(tmp['ytrue'],       (tmp['prob'] <= th).astype(int))
    prs_10 = precision_score(tmp['ytrue'],(tmp['prob'] <= th).astype(int))
   
    acc_20 = accuracy_score( tmp['ytrue'], (tmp['prob'] <= th * 2).astype(int))
    rcl_20 = recall_score(   tmp['ytrue'],   (tmp['prob'] <= th * 2).astype(int))
    f1__20 = f1_score(       tmp['ytrue'],       (tmp['prob'] <= th * 2).astype(int))
    prs_20 = precision_score(tmp['ytrue'],(tmp['prob'] <= th * 2).astype(int))
    
    acc_30 = accuracy_score(tmp['ytrue'], (tmp['prob'] <= th * 3).astype(int))
    rcl_30 = recall_score(tmp['ytrue'],   (tmp['prob'] <= th * 3).astype(int))
    f1__30 = f1_score(tmp['ytrue'],       (tmp['prob'] <= th * 3).astype(int))
    prs_30 = precision_score(tmp['ytrue'],(tmp['prob'] <= th * 3).astype(int))
    

    
    avgt = tmp['ts'].loc[1:].mean()
    tmp.to_csv(f'tmp/{model.model}.csv')
    results.loc[len(results)] = [model.model, roc, 
                                acc_10,
                                rcl_10,
                                f1__10,
                                prs_10,
                                acc_20,
                                rcl_20,
                                f1__20,
                                prs_20,
                                acc_30,
                                rcl_30,
                                f1__30,
                                prs_30,
                                 avgt]
    del model
results.to_csv('results_kbase_soft.csv', index=False)
