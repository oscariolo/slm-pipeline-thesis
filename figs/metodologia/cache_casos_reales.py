"""Extrae los casos reales de la sección Caché semántica (figuras de cache_variantes.py).

Reconstruye el flujo de la simulación (experimento qwen35_stream_qwen3emb06b_batchinj, Qwen3.5-9B base),
repite la lógica de la caché por evento (variantes exacta y vía rápida exacta) sobre las respuestas
registradas del SLM y comprueba que la ruta de cada lote coincide con la registrada; para la caché por
lote (umbral 0.99) busca, con los embeddings guardados, el lote guardado más parecido a cada lote.
Uso (desde Tesis/TesisPipelineDev/scripts/):
  .venv/bin/python ../../../slm-pipeline-thesis/figs/metodologia/cache_casos_reales.py <dir_salida>
Paso 1: reconstrucción del flujo y de la caché por evento.
"""
import json, sys, pickle, collections
sys.path.insert(0, '.')
from simulation.stream_server import background_events, build_plan
from log_analysis.core.log_ingestor import LogMasker
from log_analysis.models.event_cache import event_key
E='analysis/experiments/qwen35_stream_qwen3emb06b_batchinj/'
cfg=json.load(open(E+'experiment.json'))
cat=json.load(open(cfg['injection']['catalog']))
d,inj=cfg['data'],cfg['injection']
bg=background_events(d['processed_logs'],d['batch_gt'],d['gt_batch_size'],None)
items,incs=build_plan(bg,cat['incidents'],50,inj['every_batches'],inj['warmup_batches'],inj['seed'],align=cat.get('unit')=='batch')
m=LogMasker(True,True,True)
batches=[[m.mask(it['text']) for it in items[i:i+50]] for i in range(0,len(items),50)]
inc_of={}
for it_i,it in enumerate(items):
    if 'incident' in it: inc_of[it_i//50]=it['incident']
print('batches',len(batches),'incidents',len(incs))
def load(run):
    return {r['batch_id']:r for r in map(json.loads,open(E+'qwen35/'+run+'/pipeline/hf.co-unsloth-Qwen3.5-9B-GGUF-Q6_K/log_analysis.jsonl'))}
slm=load('slm')
pickle.dump(dict(batches=batches,inc_of=inc_of,incs=incs),open(sys.argv[1]+'/stream.pkl','wb'))
for run,fast in (('event_exact',False),('fastpath_exact',True)):
    log=load(run); store={}; trace=[]; mism=0
    for b,ev in enumerate(batches):
        keys=list(dict.fromkeys(event_key(e) for e in ev))
        known={k:store.get(k) for k in keys}
        if keys and all(v is False for v in known.values()): route,err='cache_normal',False
        elif fast and all(v is not None for v in known.values()) and any(known.values()): route,err='cache_error',True
        else:
            r=slm[b]; route,err='slm',bool(r['error_found'])
            if r['is_valid_response']:
                unk=[k for k,v in known.items() if v is None]
                for k in (keys if not err else unk):
                    if k not in store or (store[k] and not err): store[k]=err
        trace.append(dict(b=b,route=route,err=err,known=known))
        if log[b]['route']!=route: mism+=1
    print(run,'mismatches',mism, collections.Counter(t['route'] for t in trace))
    pickle.dump(trace,open(sys.argv[1]+f'/{run}.pkl','wb'))

# Paso 2: caché por lote (umbral 0.99).
import sqlite3, hashlib, numpy as np
S=sys.argv[1]; st=pickle.load(open(S+"/stream.pkl","rb")); B=st["batches"]
db=sqlite3.connect('embeddings/qwen3_embedding_06b_d512/vectors.sqlite')
name='Qwen/Qwen3-Embedding-0.6B@512'
def vec(text):
    k=hashlib.sha1(f"{name}\x00{text}".encode()).hexdigest()
    r=db.execute('select vec from vectors where key=?',(k,)).fetchone()
    if r is None: return None
    v=np.frombuffer(r[0],dtype=np.float32); return v/np.linalg.norm(v)
def btext(b): return "\n".join(f"[{b*50+i}] {e}" for i,e in enumerate(B[b]))
print('test masked', vec(btext(10)) is not None)
E='analysis/experiments/qwen35_stream_qwen3emb06b_batchinj/qwen35/batch_0.99/pipeline/hf.co-unsloth-Qwen3.5-9B-GGUF-Q6_K/log_analysis.jsonl'
log={r['batch_id']:r for r in map(json.loads,open(E))}
V=[vec(btext(b)) for b in range(len(B))]
miss=[b for b,v in enumerate(V) if v is None]; print('missing',miss[:40])
stored=[]; out={}; bad=0
for b in range(len(B)):
    if V[b] is None:
        out[b]=(None,None,log[b]['route'],log[b]['error_found'])
        if log[b]['route']=='slm' and log[b]['is_valid_response']: print('stored-missing',b)
        continue
    if stored:
        ss=[s for s in stored if V[s] is not None]; M=np.stack([V[s] for s in ss]); sims=M@V[b]; j=int(sims.argmax()); best,sim=ss[j],float(sims[j])
    else: best,sim=None,0.0
    r=log[b]
    if r['similarity'] is not None and abs(r['similarity']-sim)>1e-3: bad+=1
    out[b]=(best,sim,r['route'],r['error_found'])
    if r['route']=='slm' and r['is_valid_response']: stored.append(b)
print('sim mismatches',bad)
pickle.dump(out,open(S+'/batch099.pkl','wb'))
