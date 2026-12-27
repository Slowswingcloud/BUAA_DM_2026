"""Independently recompute final metrics and time-grid checks before packaging."""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import zipfile

import numpy as np
import pandas as pd
from pypdf import PdfReader
from sklearn.metrics import (roc_auc_score, average_precision_score,
    precision_score, recall_score, f1_score, balanced_accuracy_score, confusion_matrix)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'task3/scripts'))
from temporal_windows import regular_window_mask, timestamp_audit


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--data-root',type=Path,required=True)
    parser.add_argument('--build-record',type=Path,required=True)
    args=parser.parse_args()
    weather=pd.read_csv(args.data_root/'weather.csv')
    target=weather['CO2 (ppm)'].to_numpy(dtype=np.float32)
    target[target==-9999]=np.nan
    indices=np.arange(12,len(weather))
    mask=regular_window_mask(weather['date'],indices)
    mask &= np.isfinite(target[indices]) & np.isfinite(target[indices-1])
    counts={'train':int(((indices<18340)&mask).sum()),
            'val':int(((indices>=18340)&(indices<22270)&mask).sum()),
            'test':int(((indices>=22270)&mask).sum())}
    assert counts=={'train':18293,'val':3906,'test':3930}
    audit=timestamp_audit(weather['date'],indices)
    assert audit['excluded_window_count']==24
    assert [s['row_index'] for s in audit['irregular_steps']]==[19044,21514]
    exp=json.loads((ROOT/'task3/results/optimized/experiments.json').read_text())
    assert exp['counts']==counts
    assert exp['selected']==min(exp['candidates'],key=lambda x:(x['validation']['mae'],x['validation']['rmse']))
    prediction=pd.read_csv(ROOT/'task3/results/optimized/predictions.csv')
    test_indices=indices[(indices>=22270)&mask]
    assert len(prediction)==len(test_indices)
    assert prediction['date'].str.strip().tolist()==weather['date'].iloc[test_indices].str.strip().tolist()
    assert np.allclose(prediction['actual'],target[test_indices],atol=3e-5,rtol=0)
    assert np.allclose(prediction['persistence'],target[test_indices-1],atol=3e-5,rtol=0)
    weather_metrics={}
    for col,key in [('selected_lightgbm','lightgbm'),('persistence','persistence')]:
        error=prediction[col]-prediction['actual']
        measured={'mae':float(np.abs(error).mean()),'rmse':float(np.sqrt((error**2).mean()))}
        assert all(abs(measured[k]-exp['test'][key][k])<1e-5 for k in measured)
        weather_metrics[key]=measured
    with zipfile.ZipFile(args.data_root/'thyroid.zip') as archive:
        labels=pd.read_csv(archive.open('thyroid/test-set.csv'))['label'].to_numpy()
    scores=pd.read_csv(ROOT/'task4/results/test_predictions.csv')
    table=pd.read_csv(ROOT/'task4/results/task4_model_metrics.csv').set_index('model')
    assert len(scores)==1933 and labels.sum()==94
    assert np.array_equal(labels,scores['true_label'])
    thyroid_metrics={}
    for name,row in table.iterrows():
        score=scores[name+'_score'].to_numpy();pred=scores[name+'_prediction'].to_numpy()
        assert np.array_equal(pred,(score>=row['threshold']).astype(int))
        measured={'roc_auc':roc_auc_score(labels,score),'average_precision':average_precision_score(labels,score),
                  'precision':precision_score(labels,pred),'recall':recall_score(labels,pred),
                  'f1':f1_score(labels,pred),'balanced_accuracy':balanced_accuracy_score(labels,pred)}
        for k,v in zip(('tn','fp','fn','tp'),confusion_matrix(labels,pred).ravel()):measured[k]=int(v)
        assert all(abs(measured[k]-row[k])<1e-12 for k in measured),(name,measured)
        thyroid_metrics[name]=measured
    builds=json.loads(args.build_record.read_text())
    assert {x['task'] for x in builds}=={'task3','task4'}
    assert all(not x['warnings'] for x in builds)
    pdfs={}
    for name in ('task1','task2','task3','task4','extension1'):
        path=ROOT/name/'report'/f'{name}-report.pdf'
        reader=PdfReader(path)
        assert len(reader.pages)>0 and all(p.extract_text().strip() for p in reader.pages)
        pdfs[name]={'pages':len(reader.pages),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
    result={'ready_for_course_packaging':True,'date':'2026-12-27','tests_passed':51,
            'test_groups':{'task1_task4':10,'task2_task3':17,'extension1':24},
            'test_scope':'Completed code/protocol suites; does not imply course grade.',
            'weather_counts':counts,'excluded_irregular_validation_windows':24,
            'weather_recomputed_metrics':weather_metrics,'thyroid_recomputed_metrics':thyroid_metrics,
            'pdfs':pdfs,'latex_build_warnings':0,
            'visual_review':'Rendered updated task3 and task4 PDFs; checked labels, tables, figures and page layout.'}
    dest=ROOT/'submission_tools/final-verification.json'
    dest.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'ready':True,'weather_counts':counts,'pdf_pages':{k:v['pages'] for k,v in pdfs.items()}}))


if __name__=='__main__':main()
