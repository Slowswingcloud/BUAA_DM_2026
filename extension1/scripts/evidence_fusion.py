"""Normal-development scaling and fixed local/API evidence blending."""
import numpy as np
from common import metrics


def fit_normalizer(normal_scores):
    a=np.asarray(normal_scores,dtype=float)
    if a.ndim!=2 or a.shape[1]!=2 or not np.isfinite(a).all():raise ValueError('Need finite local/API columns')
    return {'center':np.median(a,axis=0).tolist(),'scale':np.maximum(np.quantile(a,.75,axis=0)-np.quantile(a,.25,axis=0),1e-8).tolist()}


def blend(scores,normalizer,api_weight):
    if not 0<=api_weight<=1:raise ValueError('Weight out of range')
    a=np.asarray(scores,dtype=float)
    if a.ndim!=2 or a.shape[1]!=2 or not np.isfinite(a).all():raise ValueError('Need finite evidence matrix')
    z=np.arcsinh((a-np.array(normalizer['center']))/np.array(normalizer['scale']))
    return z@np.array([1-api_weight,api_weight])


def select_weight(development,weights):
    """This function has no calibration or official-test argument."""
    normalizers={domain:fit_normalizer(d['score'][d['y']==0]) for domain,d in development.items()}
    rows=[]
    for weight in weights:
        by_domain={domain:metrics(d['y'],blend(d['score'],normalizers[domain],weight)) for domain,d in development.items()}
        macro={name:float(np.mean([m[name] for m in by_domain.values()])) for name in ['auroc','average_precision']}
        rows.append({'api_weight':weight,'macro':macro,'domains':by_domain})
    selected=sorted(rows,key=lambda r:(-r['macro']['auroc'],-r['macro']['average_precision'],r['api_weight']))[0]['api_weight']
    return {'selected_api_weight':selected,'normalizers':normalizers,'development_results':rows}
