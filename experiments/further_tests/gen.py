# writes one job folder per (model, cell, seed)
import os, re, glob, shutil, yaml
H=os.path.expanduser('~/rdagent-project'); T='/mnt/data/rdagent-store/further_tests'
D=lambda *a: dict(zip(('train_start','train_end','valid_start','valid_end','test_start','test_end'),a))
base=D('2008-01-01','2014-12-31','2015-01-01','2016-12-31','2017-01-01','2020-08-01')
CELLS={'cn300':('csi300',base),'cn500':('csi500',base),'ndx':('ndx',D(*list(base.values())[:5],'2020-10-30')),
 'early':('csi300',D('2006-01-01','2010-12-31','2011-01-01','2012-12-31','2013-01-01','2016-12-31')),
 'wf2021':('csi300',D('2012-01-01','2018-12-31','2019-01-01','2020-12-31','2021-01-01','2021-12-31')),
 'wf2022':('csi300',D('2013-01-01','2019-12-31','2020-01-01','2021-12-31','2022-01-01','2022-12-31')),
 'wf2023':('csi300',D('2014-01-01','2020-12-31','2021-01-01','2022-12-31','2023-01-01','2023-12-31'))}
MK={'csi300':dict(uri='~/.qlib/qlib_data/cn_data',region='cn',market='csi300',bench='SH000300',topk=50,drop=5,limit=0.095,oc=0.0005,cc=0.0015,mc=5),
    'csi500':dict(uri='~/.qlib/qlib_data/cn_data',region='cn',market='csi500',bench='SH000905',topk=50,drop=5,limit=0.095,oc=0.0005,cc=0.0015,mc=5),
    'ndx':dict(uri='/us_data',region='us',market='nasdaq100',bench='^ndx',topk=20,drop=2,limit=None,oc=0.0005,cc=0.0005,mc=1)}
def templated(src,m):
    s=open(f'{T}/conf/{src}').read()
    for pat,new in ((r'provider_uri: .*',f'provider_uri: "{m["uri"]}"'),(r'region: .*',f'region: {m["region"]}'),(r'market: &market .*',f'market: &market {m["market"]}'),
        (r'benchmark: &benchmark .*',f'benchmark: &benchmark "{m["bench"]}"'),(r'topk: \d+',f'topk: {m["topk"]}'),(r'n_drop: \d+',f'n_drop: {m["drop"]}'),
        (r'limit_threshold: .*',f'limit_threshold: {"null" if m["limit"] is None else m["limit"]}'),(r'open_cost: .*',f'open_cost: {m["oc"]}'),(r'close_cost: .*',f'close_cost: {m["cc"]}'),
        (r'min_cost: .*',f'min_cost: {m["mc"]}'),(r'num_threads: 20',"num_threads: 4"),(r'n_jobs: 20','n_jobs: 4')):
        s,k=re.subn(pat,lambda _:new,s)
        assert k==1 or pat.startswith(('num_threads','n_jobs')),(src,pat,k)
    return s
def stock(src,m,d,seed):
    c=yaml.safe_load(open(f'{T}/conf/{src}'))
    c['qlib_init']={'provider_uri':m['uri'],'region':m['region']}; c['market']=m['market']; c['benchmark']=m['bench']
    h=c['task']['dataset']['kwargs']['handler']['kwargs']
    h.update(start_time=d['train_start'],end_time=d['test_end'],fit_start_time=d['train_start'],fit_end_time=d['train_end'],instruments=m['market'])
    c['task']['dataset']['kwargs']['segments']={k:[d[k+'_start'],d[k+'_end']] for k in ('train','valid','test')}
    p=next(r for r in c['task']['record'] if r['class']=='PortAnaRecord')['kwargs']['config']
    p['strategy']['kwargs'].update(topk=m['topk'],n_drop=m['drop'])
    p['backtest'].update(start_time=d['test_start'],end_time=d['test_end'],benchmark=m['bench'])
    p['backtest']['exchange_kwargs'].update(limit_threshold=m['limit'],open_cost=m['oc'],close_cost=m['cc'],min_cost=m['mc'])
    c['port_analysis_config']=p; c['data_handler_config']=h
    k=c['task']['model']['kwargs']
    if 'n_jobs' in k: k['n_jobs']=4
    if 'num_threads' in k: k['num_threads']=4
    if seed: k['seed']=seed
    return yaml.safe_dump(c,sort_keys=False)
def job(model,cell,seed):
    mk,d=CELLS[cell]; m=MK[mk]; name=f'{model}__{cell}__s{seed}'; j=f'{T}/jobs/{name}'; os.makedirs(j,exist_ok=True)
    shutil.copy(H+'/seedtest2/src_model/read_exp_res.py',j)
    env=dict(l.rstrip('\n').split('=',1) for l in open(H+'/seedtest2/env_model.list')); env.update(d)
    if model=='gru':
        conf=templated('gru_cn300.yaml',m)
        pre=f'import os, random\nimport numpy as np\nimport torch\n_SEED = {seed}\nrandom.seed(_SEED); np.random.seed(_SEED); torch.manual_seed(_SEED)\n'
        open(j+'/model.py','w').write(pre+open(H+'/seedtest2/src_model/model.py').read())
    elif model=='lgb20': conf=templated('lgb20_cn300.yaml',m)
    elif model=='stockgru': conf=stock('stock_gru_cn300.yaml',m,d,seed)
    elif model=='lgb158': conf=stock('lgb158_cn300.yaml',m,d,None)
    open(j+'/conf.yaml','w').write(conf)
    open(j+'/env.list','w').write(''.join(f'{k}={v}\n' for k,v in env.items()))
    assert d['test_end']<='2023-12-31'
    return name
order=[]
# deterministic baselines first (quick)
for mdl,cell in (('lgb20','ndx'),('lgb158','ndx'),('lgb20','cn500'),('lgb158','cn500'),('lgb158','cn300'),('lgb20','early'),('lgb20','wf2021'),('lgb20','wf2022'),('lgb20','wf2023')):
    order.append(job(mdl,cell,0))
# then seeds, round robin so coverage stays balanced whenever it stops
for s in range(1,6):
    for mdl,cell in (('gru','ndx'),('stockgru','ndx'),('stockgru','cn300'),('gru','cn500'),('gru','early'),('gru','wf2021'),('gru','wf2022'),('gru','wf2023'),('stockgru','cn500')):
        order.append(job(mdl,cell,s))
open(T+'/queue.txt','w').write('\n'.join(order)+'\n'); print(len(order),'jobs')
