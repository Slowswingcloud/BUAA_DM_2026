"""Budget-shared, journalled Pro/Flash numeric comparison, no automatic paid retry."""
import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
import io
import json
import os
import threading
import time
import uuid
import zipfile
import requests
import numpy as np
from common import BASE,ROOT,NormalCalibrator,metrics,record_event,save_json
from api_budget import account_lock,total_spend
from api_credentials import load_deepseek_key
from batched_numeric_protocol import make_plan,NumericBuilder,parse_scores,unique_stage_scores

EXPERIMENT_SUFFIX='batched20'


def summarize(folder,plan):
    rows=[json.loads(s) for s in (folder/'responses.jsonl').read_text(encoding='utf-8').splitlines()]
    cal=unique_stage_scores(rows,'calibration');hold=unique_stage_scores(rows,'holdout')
    output={'model':plan['model'],'plan_hash':plan['plan_hash'],'expected_test':1933,'valid_test':len(hold),
            'expected_calibration':282,'valid_calibration':len(cal),'full_coverage':len(hold)==1933 and len(cal)==282,
            'attempts':len(rows),'failed_attempts':sum(r['status']!='ok' for r in rows),
            'incremental_cost_upper_usd':sum(r['conservative_cost_usd'] for r in rows),'global_cost_upper_usd':total_spend()}
    dev=unique_stage_scores(rows,'development');permuted=unique_stage_scores(rows,'development_permuted');single=unique_stage_scores(rows,'development_single')
    output['batch_order_sensitivity']={label:{'paired_n':len(set(dev)&set(other)),
        'max_absolute_score_change':max([abs(dev[i]-other[i]) for i in set(dev)&set(other)],default=0.)} for label,other in [('permuted',permuted),('single',single)]}
    if hold and cal:
        with zipfile.ZipFile(ROOT/'thyroid.zip') as archive:
            data=np.genfromtxt(io.BytesIO(archive.read('thyroid/test-set.csv')),delimiter=',',skip_header=1)
        indices=np.array(sorted(int(i.split(':')[1]) for i in hold));s=np.array([hold[f'table_test:{i}'] for i in indices])
        y=data[indices,6].astype(int);p=NormalCalibrator().fit(list(cal.values())).p_values(s)
        if len(np.unique(y))==2:
            output['valid_samples_only']=metrics(y,s,p);output['alpha010']=metrics(y,s,p,alpha=.10)
        np.savez_compressed(folder/'holdout_predictions.npz',indices=indices,y=y,score=s,pvalue=p)
    save_json(folder/'comparison_results.json',output);print(json.dumps(output),flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--model',choices=['pro','flash'],default='pro')
    parser.add_argument('--stage',choices=['prepare','development','calibration','holdout','summarize'],default='prepare')
    parser.add_argument('--workers',type=int,choices=[1,2,3],default=2);parser.add_argument('--limit',type=int)
    parser.add_argument('--max-cost-usd',type=float,default=1.);parser.add_argument('--retry-failed-once',action='store_true')
    args=parser.parse_args()
    if not 0<args.max_cost_usd<=1:raise ValueError('Existing authorization permits at most USD1 cumulative')
    model='deepseek-v4-pro' if args.model=='pro' else 'deepseek-flash'
    folder=BASE/'results'/f'deepseek_{args.model}_{EXPERIMENT_SUFFIX}';folder.mkdir(parents=True,exist_ok=True)
    path=folder/'frozen_plan.json';candidate=make_plan(model)
    if path.exists():
        plan=json.loads(path.read_text())
        if args.stage!='summarize':assert plan['plan_hash']==candidate['plan_hash']
    else:plan=candidate;save_json(path,plan);record_event('numeric_api_plan_frozen',model=model,plan_hash=plan['plan_hash'])
    if args.stage=='prepare':
        builder=NumericBuilder(plan);reserves=[builder.build(t)[1] for t in plan['tasks']]
        report={'plan_hash':plan['plan_hash'],'model':model,'generation_calls':0,'requests':len(reserves),
                'max_request_reserve_usd':max(reserves),'all_requests_all_miss_preflight_sum_usd':sum(reserves),
                'shared_spent_usd':total_spend(),'shared_cap_usd':args.max_cost_usd,
                'note':'sum of conservative token-byte reserves is not expected invoice; every request is separately bounded before sending'}
        save_json(folder/'request_plan_summary.json',report);print(json.dumps(report),flush=True);return
    if args.stage=='summarize':summarize(folder,plan);return
    output=folder/'responses.jsonl';journal=folder/'attempts.jsonl'
    rows=[json.loads(s) for s in output.read_text(encoding='utf-8').splitlines()] if output.exists() else []
    completed={r.get('attempt_id') for r in rows}
    attempts=[json.loads(s) for s in journal.read_text(encoding='utf-8').splitlines()] if journal.exists() else []
    for attempt in attempts:
        if attempt['attempt_id'] not in completed:
            recovered={**attempt,'status':'error','error':'interrupted_cost_unknown','conservative_cost_usd':attempt['reserved_cost_usd']}
            with output.open('a',encoding='utf-8') as handle:handle.write(json.dumps(recovered)+'\n')
            rows.append(recovered)
    assert all(r['plan_hash']==plan['plan_hash'] for r in rows)
    done={r['id'] for r in rows if r['status']=='ok'};counts={}
    for row in rows:counts[row['id']]=counts.get(row['id'],0)+1
    if args.stage in ['calibration','holdout']:
        needed={t['id'] for t in plan['tasks'] if t['role'].startswith('development')}
        if not needed<=done:raise RuntimeError('Complete development format/ordering checks first')
    if args.stage=='holdout':
        needed={t['id'] for t in plan['tasks'] if t['role']=='calibration'}
        if not needed<=done:raise RuntimeError('Complete every frozen normal calibration batch first')
    tasks=[t for t in plan['tasks'] if (t['role'].startswith('development') if args.stage=='development' else t['role']==args.stage)
           and t['id'] not in done and counts.get(t['id'],0)<(2 if args.retry_failed_once else 1)]
    if args.limit is not None:tasks=tasks[:args.limit]
    state={'spent':total_spend(),'reserved':0.,'completed':0,'errors':0,'budget_skipped':0,'consecutive_errors':0,'halt_reason':None}
    builder=NumericBuilder(plan);key=load_deepseek_key();lock=threading.Lock();local=threading.local()
    def call(task):
        body,reserve=builder.build(task)
        with lock:
            if state['halt_reason']:return
            if state['spent']+state['reserved']+reserve>args.max_cost_usd:state['budget_skipped']+=1;return
            state['reserved']+=reserve;attempt_id=uuid.uuid4().hex
            attempt={**task,'attempt_id':attempt_id,'plan_hash':plan['plan_hash'],'requested_model':model,'reserved_cost_usd':reserve}
            with journal.open('a',encoding='utf-8') as handle:
                handle.write(json.dumps(attempt)+'\n');handle.flush();os.fsync(handle.fileno())
        row={**attempt,'status':'error'};cost=reserve;start=time.perf_counter()
        try:
            if not hasattr(local,'session'):
                local.session=requests.Session();local.session.mount('https://',requests.adapters.HTTPAdapter(max_retries=0,pool_connections=1,pool_maxsize=1))
            response=local.session.post('https://api.deepseek.com/chat/completions',json=body,headers={'Authorization':'Bearer '+key},timeout=(20,120))
            if response.status_code>=400:
                row['error']='http_'+str(response.status_code)
                if response.status_code in [400,401,402,403,404]:
                    with lock:state['halt_reason']='nonretryable_'+row['error']
            else:
                payload=response.json();usage=payload.get('usage',{});prices=plan['prices_peak_usd_per_million']
                prompt=usage.get('prompt_tokens',0);cached=max(0,min(prompt,usage.get('prompt_cache_hit_tokens',usage.get('prompt_tokens_details',{}).get('cached_tokens',0))))
                if usage:cost=((prompt-cached)*prices['input']+cached*prices['cached_input']+usage.get('completion_tokens',0)*prices['output'])/1e6
                row.update({'usage':usage,'returned_model':payload.get('model'),'response_id':payload.get('id'),'system_fingerprint':payload.get('system_fingerprint'),
                            'finish_reason':payload['choices'][0].get('finish_reason')})
                content=payload['choices'][0]['message'].get('content') or '';row['raw_answer']=content
                row['scores']=parse_scores(content,len(task['sample_ids']));row['status']='ok'
        except requests.RequestException as error:row['error']='network_or_timeout_'+type(error).__name__
        except (ValueError,KeyError,IndexError,TypeError) as error:row['error']='parse_'+type(error).__name__
        row['conservative_cost_usd']=cost;row['seconds']=time.perf_counter()-start
        with lock:
            state['reserved']-=reserve;state['spent']+=cost;state['completed']+=1;state['errors']+=int(row['status']!='ok')
            state['consecutive_errors']=state['consecutive_errors']+1 if row['status']!='ok' else 0
            if state['consecutive_errors']>=5:state['halt_reason']='five_consecutive_errors'
            if cost>reserve+1e-8:state['halt_reason']='provider_usage_exceeded_preflight_bound'
            with output.open('a',encoding='utf-8') as handle:handle.write(json.dumps(row,ensure_ascii=False)+'\n');handle.flush();os.fsync(handle.fileno())
            if state['completed']%10==0 or row['status']!='ok':print(json.dumps({'stage':args.stage,**state}),flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures=[executor.submit(call,t) for t in tasks]
        for future in as_completed(futures):future.result()
    save_json(folder/f'{args.stage}_status.json',state);record_event('batched_numeric_stage_finished',model=model,stage=args.stage,**state)
    print(json.dumps({'stage':args.stage,**state}),flush=True)


if __name__=='__main__':
    with account_lock():main()
