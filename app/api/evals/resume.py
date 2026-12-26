"""Resume a catalog experiment from app with python -m api.evals.resume STAGE.

Requires the 170 saved hybrid, dense and BM25 results. Each stage skips saved
cases. Run only one process per stage and finish reranking before agent.
"""
import argparse, os
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('stage',choices=['rerank','agent','generate','judge','summary','publish'])
parser.add_argument('--mode', choices=['rerank','agent'], default='rerank')
parser.add_argument('--limit', type=int)
parser.add_argument('--workers', type=int, default=3)
if __name__!='__main__':
    raise ImportError('Use python -m api.evals.resume')
opts=parser.parse_args()
os.environ.setdefault('LANGSMITH_PROJECT','Shopping-RAG-170')
os.environ.setdefault('LANGSMITH_TRACING','true' if opts.stage=='agent' else 'false')
os.environ.setdefault('OMNI_BASE_URL','http://127.0.0.1:20128/v1/')
os.environ.setdefault('QDRANT_URL','http://127.0.0.1:6333')
import json,time,urllib.request as u,urllib.error as err
from pathlib import Path
from dotenv import dotenv_values
env=dotenv_values('../.env')
out=Path('api/evals/results/ls170')
rows=list(map(json.loads,Path('api/evals/catalog_cases.jsonl').read_text().splitlines()))
def api(url,key,body):
 req=u.Request(url,data=json.dumps(body).encode(),headers={'Authorization':'Bearer '+env[key],'Content-Type':'application/json'})
 return json.load(u.urlopen(req,timeout=160))

if opts.stage=="rerank":
    from api.evals.ablation import metrics
    last=0
    for i,case in enumerate(rows):
     path=out/f'rerank_{i}.json'
     if path.exists():continue
     d=json.loads((out/f'hybrid_{i}.json').read_text())
     assert d['question']==case['inputs']['question']
     for attempt in range(3):
      time.sleep(max(0,6.6+last-time.monotonic()))
      last=time.monotonic()
      try:
       r=api('https://api.cohere.com/v2/rerank','CO_API_KEY',dict(model='rerank-v4.0-fast',query=d['question'],documents=[x['description'] for x in d['docs']],top_n=5))
       docs=[d['docs'][x['index']] for x in r['results']]
       ids=[x['parent_asin'] for x in docs]
       d.update(mode='rerank',docs=docs,ids=ids,**metrics(ids,set(case['outputs']['reference_context_ids'])))
       path.write_text(json.dumps(d))
       print(i,len(list(out.glob('rerank_*.json'))))
       break
      except err.HTTPError as e:
       print('error',e.code)
       if e.code!=429 or attempt==2:raise
       time.sleep(65)
      except (TimeoutError,err.URLError) as e:
       print(type(e).__name__,str(e)[:100])
       if attempt==2:raise
    

if opts.stage=="agent":
    from dotenv import load_dotenv
    load_dotenv('../.env')
    from api.evals.ablation import evaluate
    from agents import tools
    from agents.graph import run_agent
    from functools import partial
    import traceback,threading,concurrent.futures as cf,os
    tools.QdrantClient=partial(tools.QdrantClient,timeout=90,check_compatibility=False,trust_env=False)
    import openai,httpx
    original=openai.OpenAI
    class Local(original):
     def __init__(self,*args,**kwargs):
      if kwargs.get('base_url','').startswith('http://127.0.0.1:'):
       kwargs['http_client']=httpx.Client(trust_env=False,timeout=150)
       kwargs['max_retries']=1
      super().__init__(*args,**kwargs)
    openai.OpenAI=Local
    lock=threading.Lock()
    quota_exhausted=threading.Event()
    last=0
    old=tools.cohere_client.rerank
    def limited(**kw):
     global last
     with lock:
      time.sleep(max(0,last+7.2-time.monotonic()))
      last=time.monotonic()
     return old(**kw)
    tools.cohere_client.rerank=limited
    def one(i):
     if quota_exhausted.is_set():
      return False
     path=out/f'agent_{i}.json'
     if path.exists():return True
     try:
      row=evaluate(rows[i],'agent',False)
      if not row['answer'].strip():raise ValueError('empty')
      path.write_text(json.dumps(row))
      print('agent',i,len(row['ids']),round(row['seconds']))
      return True
     except Exception as exc:
      if 'daily free allocation' in (str(exc)+' '+str(exc.__cause__)).lower():
       quota_exhausted.set()
       return False
      print(i,type(exc).__name__,type(exc.__cause__).__name__,getattr(exc,'status_code',None),[x.name for x in traceback.extract_tb(exc.__traceback__)][:27])
      return False
    
    from types import SimpleNamespace
    def embedding(text,model='@cf/baai/bge-m3'):
     res=api('https://api.cloudflare.com/client/v4/accounts/'+env['CLOUDFLARE_ACCOUNT_ID']+'/ai/v1/embeddings','CLOUDFLARE_API_KEY',dict(model=model,input=[text]))
     return res['data'][0]['embedding']
    def co(**kw):
     for attempt in range(2):
      try:
       res=api('https://api.cohere.com/v2/rerank','CO_API_KEY',kw)
       break
      except err.HTTPError as e:
       if e.code!=429 or attempt:raise
       print('cooldown',e.read(150))
       time.sleep(65)
     return SimpleNamespace(results=[SimpleNamespace(**r) for r in res['results']])
    tools.get_embedding=embedding
    old=co
    
    for pass_id in range(1 if opts.limit else 2):
     pending=[i for i in range(170) if not (out/f'agent_{i}.json').exists()]
     pending=pending[:opts.limit]
     if not pending:break
     with cf.ThreadPoolExecutor(opts.workers) as pool:
      for offset in range(0,len(pending),6):
       checks=list(pool.map(one,pending[offset:offset+6]))
       if quota_exhausted.is_set():
        raise SystemExit('Cloudflare daily quota exhausted. Saved cases retained. Resume after reset.')
       if len(checks)>=3 and not any(checks):raise RuntimeError('No successful agent responses in batch')
    print('total agents',len(list(out.glob('agent_*.json'))))

if opts.stage=="generate":
    import hashlib,concurrent.futures as cf
    answers=out/'answers'
    bm=list(map(json.loads,(out.parent/'catalog170/bm25_retrieval.jsonl').read_text().splitlines()))
    items={x['parent_asin']:x for f in out.glob('hybrid_*.json') for x in json.loads(f.read_text())['docs']}
    cfurl='https://api.cloudflare.com/client/v4/accounts/'+env['CLOUDFLARE_ACCOUNT_ID']+'/ai/v1/'
    def task(i,mode):
     row=bm[i] if mode=='bm25' else json.loads((out/f'{mode}_{i}.json').read_text())
     ids=row['ids'][:5]
     assert row['question']==rows[i]['inputs']['question']
     digest=hashlib.sha256(json.dumps([i,ids]).encode()).hexdigest()[:16]
     docs=([items[k] for k in ids] if mode=='bm25' else row['docs'][:5])
     return answers/(digest+'.json'),dict(question=row['question'],ids=ids,contexts=[x['description'] for x in docs]),docs
    def gen(t):
     path,row,docs=t
     if path.exists():return 'cached'
     context=''.join("- ID:{parent_asin},rating:{average_rating},description:{description}\n".format(**d) for d in docs)
     messages=[dict(role='system',content='Answer shopping questions only from these products. If no match, say so.\n'+context),dict(role='user',content=row['question'])]
     t0=time.monotonic()
     try:
      r=api(cfurl+'chat/completions','CLOUDFLARE_API_KEY',dict(model='@cf/zai-org/glm-4.7-flash',temperature=0.5,stream=False,messages=messages))
      a=r['choices'][0]['message']['content']
      if not a or not a.strip():return 'empty'
      path.write_text(json.dumps(dict(**row,answer=a,tokens=r.get('usage',{}).get('total_tokens'),seconds=time.monotonic()-t0,provider='cloudflare')))
      return 'ok'
     except Exception as e:return str(getattr(e,'code',type(e).__name__))
    
    from collections import Counter
    def batch():
     tasks={}
     for i in range(170):
      for mode in ['dense','bm25','hybrid','rerank']:
       if mode=='rerank' and not (out/f'rerank_{i}.json').exists():continue
       t=task(i,mode)
       if not t[0].exists():tasks[t[0]]=t
     jobs=list(tasks.values())[:opts.limit]
     print(len(jobs))
     counts=Counter()
     with cf.ThreadPoolExecutor(opts.workers) as pool:
      for j in range(0,len(jobs),8):
       result=list(pool.map(gen,jobs[j:j+8]))
       counts.update(result)
       print(j,counts)
       if 'ok' not in result:break
    batch()

if opts.stage=="judge":
    import asyncio,os,math,httpx,traceback
    from dotenv import load_dotenv
    load_dotenv('../.env')
    os.environ['RAGAS_DO_NOT_TRACK']='true'
    from api.evals import judge
    from ragas.run_config import RunConfig
    scored=out/'scored'
    scored.mkdir(exist_ok=True)
    async def check(limit=None,n=2):
     async with httpx.AsyncClient(trust_env=False,timeout=150) as local:
      llm=judge.LangchainLLMWrapper(judge.ChatOpenAI(model='cf/@cf/zai-org/glm-4.7-flash',temperature=0,base_url=os.environ['OMNI_BASE_URL'],api_key=env['OMNI_API_KEY'],http_async_client=local,http_client=httpx.Client(trust_env=False),max_retries=1))
      embed=judge.LangchainEmbeddingsWrapper(judge.OpenAIEmbeddings(model="@cf/baai/bge-m3",check_embedding_ctx_length=False,base_url="https://api.cloudflare.com/client/v4/accounts/"+env['CLOUDFLARE_ACCOUNT_ID']+"/ai/v1",api_key=env["CLOUDFLARE_API_KEY"]))
      config=RunConfig(timeout=180,max_retries=1)
      llm.set_run_config(config)
      embed.set_run_config(config)
      async def one(path):
       record=json.loads(path.read_text())
       sample=judge.SingleTurnSample(user_input=record['question'],response=record['answer'],retrieved_contexts=record['contexts'])
       dest=scored/path.name
       scores=json.loads(dest.read_text()) if dest.exists() else {}
       for key,metric in [('faithfulness',judge.Faithfulness(llm=llm)),('relevance',judge.ResponseRelevancy(llm=llm,embeddings=embed,strictness=3))]:
        if scores.get(key) is not None:continue
        try:
         score=float(await asyncio.wait_for(metric.single_turn_ascore(sample),timeout=330))
         scores[key]=score if math.isfinite(score) else None
        except Exception as e:
         print(key,type(e).__name__,getattr(e,'status_code',None),[s.name for s in traceback.extract_tb(e.__traceback__)][-5:])
         scores[key]=None
        dest.write_text(json.dumps(scores))
       print(path.name,scores,flush=True)
       if any(x is not None for x in scores.values()):(scored/path.name).write_text(json.dumps(scores))
       return scores
      paths=sorted(out.glob('agent_*.json'))+sorted((out/'answers').glob('*.json'))
      paths=[p for p in paths if not (scored/p.name).exists() or any(json.loads((scored/p.name).read_text()).get(k) is None for k in ('faithfulness','relevance'))][:limit]
      for i in range(0,len(paths),n):
       results=await asyncio.gather(*[one(p) for p in paths[i:i+n]])
       if not any(any(x is not None for x in r.values()) for r in results):break
    
    asyncio.run(check(opts.limit,opts.workers))

if opts.stage=="summary":
    import csv,statistics
    from api.evals.ablation import metrics
    def compare():
     percase=[]
     summary=[]
     for mode in ['dense','bm25','hybrid','rerank','agent']:
      bm=list(map(json.loads,(out.parent/'catalog170/bm25_retrieval.jsonl').read_text().splitlines()))
      group=[]
      for i,case in enumerate(rows):
       path=out/f'{mode}_{i}.json'
       if mode!='bm25' and not path.exists():continue
       r=bm[i] if mode=='bm25' else json.loads(path.read_text())
       assert r['question']==case['inputs']['question']
       ref=set(case['outputs']['reference_context_ids'])
       m=metrics(r['ids'],ref)
       rec=dict(mode=mode,case_id=i,kind=case['metadata']['kind'],question=r['question'],ref_count=len(ref),**m)
       percase.append(rec);group.append(rec)
      if not group:continue
      for k in ['all','single','comparison','price','ambiguous','negative']:
       sub=[x for x in group if k=='all' or x['kind']==k]
       if not sub:continue
       sr=dict(mode=mode,kind=k,n=len(sub),positive=sum(r['ref_count']>0 for r in sub))
       for key in ['precision5','recall5','mrr5','ndcg5','hit5','negative_any_hit']:
        vals=[x[key] for x in sub if key in x]
        if vals:sr[key]=round(statistics.mean(vals),6)
       summary.append(sr)
       if k=='all':print(sr)
     for name,records in [('per_case',percase),('summary',summary)]:
      with (out/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
       w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in records for k in r)))
       w.writeheader();w.writerows(records)
    compare()

if opts.stage=="publish":
    from dotenv import load_dotenv
    load_dotenv('../.env')
    from langsmith import Client
    from api.evals.ablation import metrics
    client=Client()
    ds='e2eb32e6-2563-49d7-804c-3db14fcf7825'
    examples=list(client.list_examples(dataset_id=ds))
    assert len(examples)==170
    def publish(mode):
     entries=[json.loads((out/f'{mode}_{i}.json').read_text()) for i in range(170)]
     lookup={x['question']:x for x in entries}
     assert len(lookup)==170 and all(e.inputs['question'] in lookup for e in examples)
     def target(inputs):
      row=lookup[inputs['question']]
      return {k:v for k,v in row.items() if k not in ('docs','contexts','searches','question')}
     def evaluate_ids(run,example):
      vals=metrics(run.outputs['ids'],set(example.outputs['reference_context_ids']))
      return {"results":[{"key":k,"score":float(v)} for k,v in vals.items()]}
     result=client.evaluate(target,data=examples,experiment_prefix='catalog170-'+mode,
      evaluators=[evaluate_ids],max_concurrency=3,metadata={'stage':'replayed retrieval IDs','cutoff':5,'collection_size':1000,'mode':mode},
      description='Offline scoring of saved Qdrant results. Timing reflects scoring only. Negative queries scored separately.')
     print('finished',mode,result.experiment_name,len(list(result)))
    
    if not any(p.name.startswith("catalog170-"+opts.mode+"-") for p in client.list_projects(reference_dataset_id=ds)):
     publish(opts.mode)

