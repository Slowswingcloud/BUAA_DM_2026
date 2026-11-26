"""Unified example-based readout: real image labels, synthetic table labels.

All algorithms/hyperparameters are shared across modalities. Encoders and the
source of available anomalous examples differ explicitly. No test-based choice.
"""
import argparse
import io
import json
import zipfile
from pathlib import Path
import joblib
import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from common import BASE,ROOT,NormalCalibrator,digest,metrics,record_event,save_json
from run_tabular import read_train,synthetic_sets

FOLDER=BASE/'results'/'unified_example_classifier'
VIEWS=['dino_cls','dino_cls_stats','wrn_global_stats']


def specs():
    return {'logistic_c01':{'kind':'logistic','c':.1},'logistic_c1':{'kind':'logistic','c':1.},
            'svm_c1':{'kind':'svm','c':1.},'svm_c10':{'kind':'svm','c':10.},
            'trees_leaf2':{'kind':'trees','leaf':2},'trees_leaf10':{'kind':'trees','leaf':10}}


def classifier(spec,x):
    if spec['kind']=='trees':
        return ExtraTreesClassifier(n_estimators=200,min_samples_leaf=spec['leaf'],class_weight='balanced',random_state=2026,n_jobs=2)
    model=LogisticRegression(C=spec['c'],class_weight='balanced',max_iter=1000,random_state=2026) if spec['kind']=='logistic' else SVC(C=spec['c'],class_weight='balanced',kernel='rbf')
    return make_pipeline(StandardScaler(),PCA(n_components=min(32,x.shape[1],len(x)-1),svd_solver='full'),model)


def scores(model,x):
    return model.decision_function(x) if hasattr(model,'decision_function') else model.predict_proba(x)[:,1]-.5


def image_features(view):
    recipe='wide_resnet50_2_448_d256' if view.startswith('wrn') else 'dinov2_small_448_d384'
    folder=BASE/'cache'/recipe
    global_features=np.load(folder/'global.npy')
    if view=='dino_cls':return global_features
    patches=np.load(folder/'patches.npy',mmap_mode='r');rows=[]
    for offset in range(0,len(patches),8):
        batch=np.asarray(patches[offset:offset+8],dtype=np.float32)
        rows.append(np.concatenate([batch.mean(axis=1),batch.std(axis=1),batch.max(axis=1)],axis=1))
    return np.concatenate([global_features,np.concatenate(rows)],axis=1)


def plan():
    manifest=json.loads((BASE/'results'/'image_manifest.json').read_text())
    images={}
    for domain in ['hazelnut','zipper']:
        split=json.loads((BASE/'results'/'images_wide_resnet50_2_448_seed2026'/domain/'split.json').read_text())
        cal=split['calibration'];training=[i for i,r in enumerate(manifest) if r['domain']==domain and r['split']=='train' and i not in cal]
        images[domain]={'training':training,'calibration':cal,'positive_training':sum(manifest[i]['label'] for i in training)}
        assert len(training)==220 and len(cal)==30 and images[domain]['positive_training']==50
    table=json.loads((BASE/'results'/'tabular_round2_seed2026'/'split.json').read_text())
    value={'specs':specs(),'image_views':VIEWS,'images':images,'table_split':table,
           'image_selection':'threefold stratified training CV, mean fold balanced accuracy; all normal calibration rows excluded from every fit/CV fold',
           'table_training':'original fit normals + three synthetic anomaly families generated only from fit normals; labels are synthetic, not clinical',
           'table_selection':'reserved train development normals + three synthetic families from development; each family BA averaged',
           'primary_choice':'one common classifier kind/hyperparameter and one image adapter view; highest equal-domain development BA over hazelnut,zipper,thyroid; ties then mean AUROC then registered order',
           'decision':'single split-conformal normal-tail calibration, alpha.05 primary, .10 sensitivity',
           'status':'exploratory after previous official results; true image training anomalies explicitly used as training examples, not normal-only',
           'test_used_for_selection':False,'code_hash':digest(Path(__file__).read_text(encoding='utf-8'))}
    value['plan_hash']=digest(value)
    return value,manifest


def develop(value,manifest):
    freeze_path=FOLDER/'freeze.json'
    if freeze_path.exists():assert json.loads(freeze_path.read_text())['plan_hash']==value['plan_hash'];return
    table=read_train();ts=value['table_split'];fit=table[ts['fit']];dev=table[ts['development']]
    train_fake=synthetic_sets(fit,fit,2096);dev_fake=synthetic_sets(fit,dev,2097)
    xt=np.concatenate([fit]+list(train_fake.values()));yt=np.r_[np.zeros(len(fit),dtype=int),np.ones(len(xt)-len(fit),dtype=int)]
    xv=np.concatenate([dev]+list(dev_fake.values()));yv=np.r_[np.zeros(len(dev),dtype=int),np.ones(len(xv)-len(dev),dtype=int)]
    table_results={}
    for name,spec in value['specs'].items():
        model=classifier(spec,xt).fit(xt,yt);sv=scores(model,xv)
        reports=[];n=len(dev);n_fake=len(next(iter(dev_fake.values())))
        for j in range(3):
            ii=np.r_[np.arange(n),np.arange(n+j*n_fake,n+(j+1)*n_fake)]
            reports.append(metrics(yv[ii],sv[ii],np.where(sv[ii]>=0,0.,1.)))
        table_results[name]={'balanced_accuracy':float(np.mean([m['balanced_accuracy'] for m in reports])),
                             'auroc':float(np.mean([m['auroc'] for m in reports])),'families':reports}
        joblib.dump(model,FOLDER/f'table_{name}.joblib',compress=3)
    image_reports={}
    for view in VIEWS:
        z=image_features(view)
        image_reports[view]={}
        for domain,part in value['images'].items():
            idx=np.array(part['training']);x=z[idx];y=np.array([manifest[i]['label'] for i in idx])
            cv=list(StratifiedKFold(3,shuffle=True,random_state=2026).split(x,y))
            reports={}
            for name,spec in value['specs'].items():
                folds=[]
                for fit_i,val_i in cv:
                    model=classifier(spec,x[fit_i]).fit(x[fit_i],y[fit_i]);s=scores(model,x[val_i])
                    folds.append(metrics(y[val_i],s,np.where(s>=0,0.,1.)))
                reports[name]={'balanced_accuracy':float(np.mean([m['balanced_accuracy'] for m in folds])),
                                'auroc':float(np.mean([m['auroc'] for m in folds])),'cv_folds':folds}
            image_reports[view][domain]=reports
        print(json.dumps({'view':view,'CV_completed':True}),flush=True)
    candidates=[]
    for view in VIEWS:
        for name in value['specs']:
            reports=[image_reports[view][d][name] for d in ['hazelnut','zipper']]+[table_results[name]]
            candidates.append({'view':view,'classifier':name,'development_ba':float(np.mean([r['balanced_accuracy'] for r in reports])),
                               'development_auroc':float(np.mean([r['auroc'] for r in reports]))})
    chosen=max(candidates,key=lambda r:(r['development_ba'],r['development_auroc']))
    frozen={'plan_hash':value['plan_hash'],'selected':chosen,'development_candidates':candidates,
            'image_cv_results':image_reports,'table_synthetic_results':table_results,'test_used_for_selection':False}
    frozen['freeze_hash']=digest(frozen);save_json(freeze_path,frozen)
    record_event('unified_example_classifier_selected',selected=chosen,freeze_hash=frozen['freeze_hash'])
    print(json.dumps({'selected':chosen}),flush=True)


def fit(value,manifest):
    frozen=json.loads((FOLDER/'freeze.json').read_text());assert frozen['plan_hash']==value['plan_hash']
    name=frozen['selected']['classifier'];view=frozen['selected']['view'];z=image_features(view)
    for domain,part in value['images'].items():
        idx=np.array(part['training']);y=np.array([manifest[i]['label'] for i in idx])
        model=classifier(value['specs'][name],z[idx]).fit(z[idx],y)
        cal=scores(model,z[part['calibration']]);c=NormalCalibrator().fit(cal)
        joblib.dump({'model':model,'calibrator':c,'image_view':view,'freeze_hash':frozen['freeze_hash']},FOLDER/f'{domain}_model.joblib',compress=3)
    table=read_train();model=joblib.load(FOLDER/f'table_{name}.joblib')
    c=NormalCalibrator().fit(scores(model,table[value['table_split']['calibration']]))
    joblib.dump({'model':model,'calibrator':c,'freeze_hash':frozen['freeze_hash']},FOLDER/'thyroid_model.joblib',compress=3)
    save_json(FOLDER/'models_frozen.json',{'freeze_hash':frozen['freeze_hash'],'calibration_not_used_in_model_or_selection':True})


def evaluate(value,manifest):
    frozen=json.loads((FOLDER/'freeze.json').read_text());assert frozen['plan_hash']==value['plan_hash']
    z=image_features(frozen['selected']['view']);report={}
    with zipfile.ZipFile(ROOT/'thyroid.zip') as archive:
        table=np.genfromtxt(io.BytesIO(archive.read('thyroid/test-set.csv')),delimiter=',',skip_header=1)
    for domain in ['hazelnut','zipper','thyroid']:
        bundle=joblib.load(FOLDER/f'{domain}_model.joblib');assert bundle['freeze_hash']==frozen['freeze_hash']
        if domain=='thyroid':idx=np.arange(len(table));x=table[:,:6];y=table[:,6].astype(int)
        else:
            idx=np.array([i for i,r in enumerate(manifest) if r['domain']==domain and r['split']=='test']);x=z[idx];y=np.array([manifest[i]['label'] for i in idx])
        s=scores(bundle['model'],x);p=bundle['calibrator'].p_values(s)
        report[domain]={'official':metrics(y,s,p),'alpha010':metrics(y,s,p,alpha=.10),'native_classifier_threshold':metrics(y,s,np.where(s>=0,0.,1.))}
        np.savez_compressed(FOLDER/f'{domain}_predictions.npz',indices=idx,y=y,score=s,pvalue=p)
    macro={key:float(np.mean([r['official'][key] for r in report.values()])) for key in ['auroc','average_precision','f1','balanced_accuracy']}
    save_json(FOLDER/'holdout_results.json',{'freeze_hash':frozen['freeze_hash'],'selected':frozen['selected'],'domains':report,'macro':macro,'test_used_for_selection':False,'follow_up':True})
    print(json.dumps({'macro':macro,'domains':{d:r['official'] for d,r in report.items()}}),flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=['prepare','development','fit','holdout'],default='prepare')
    args=parser.parse_args();value,manifest=plan();path=FOLDER/'plan.json'
    if path.exists():assert json.loads(path.read_text())['plan_hash']==value['plan_hash']
    else:save_json(path,value)
    if args.stage=='development':develop(value,manifest)
    elif args.stage=='fit':fit(value,manifest)
    elif args.stage=='holdout':evaluate(value,manifest)
    else:print(json.dumps({'plan_hash':value['plan_hash'],'image_candidates':18,'shared_classifier_configs':6}),flush=True)


if __name__=='__main__':main()
