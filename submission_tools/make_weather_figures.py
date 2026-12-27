"""Figures and error analysis from the final published predictions only."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]


def main():
    initial=pd.read_csv(ROOT/'task3/results/initial/predictions.csv')
    final=pd.read_csv(ROOT/'task3/results/optimized/predictions.csv')
    assert initial['date'].equals(final['date'])
    figdir=ROOT/'task2-3-shared/report/latex/figures';figdir.mkdir(parents=True,exist_ok=True)
    start=len(final)//2;sample=final.iloc[start:start+288]
    fig,ax=plt.subplots(figsize=(8.5,3.2),layout='constrained')
    for col,label in [('actual','Observed CO2'),('persistence','Persistence'),('selected_lightgbm','Final LightGBM')]:ax.plot(np.arange(len(sample)),sample[col],label=label,lw=1)
    ax.set(xlabel='Ten-minute forecast steps (count)',ylabel='CO2 (ppm)',title='Strict time-grid experiment: official test interval')
    ax.legend(fontsize=8);fig.savefig(figdir/'weather_forecast.png',dpi=170);plt.close(fig)
    change=np.abs(final['actual']-final['persistence']);groups=[change<=1,(change>1)&(change<=5),change>5]
    names=['<=1 ppm','1-5 ppm','>5 ppm'];records=[]
    fig,ax=plt.subplots(figsize=(6.5,3.3),layout='constrained');x=np.arange(3)
    for offset,(key,label) in enumerate([('persistence','Persistence'),('lightgbm','Initial LightGBM'),('selected_lightgbm','Final LightGBM')]):
        values=initial[key] if key=='lightgbm' else final[key]
        mae=[float(np.abs(final.loc[mask,'actual']-values[mask]).mean()) for mask in groups]
        ax.bar(x+(offset-1)*.24,mae,.24,label=label)
    ax.set(xticks=x,xticklabels=names,xlabel='Observed absolute CO2 change (ppm)',ylabel='MAE (ppm)',title='Post-evaluation error analysis by change magnitude')
    ax.legend(fontsize=8);fig.savefig(figdir/'weather_errors.png',dpi=170);plt.close(fig)
    for name,mask in zip(names,groups):
        row={'group':name,'count':int(mask.sum())}
        for key in ['persistence','lightgbm','selected_lightgbm']:
            values=initial[key] if key=='lightgbm' else final[key]
            row[key]=float(np.abs(final.loc[mask,'actual']-values[mask]).mean())
        records.append(row)
    rolling=json.loads((ROOT/'task3/results/validation/weather_rolling.json').read_text())
    fig,axes=plt.subplots(1,2,figsize=(7.8,3.1),layout='constrained')
    for ax,metric in zip(axes,['mae','rmse']):
        for variant,label in [('multiscale','V2: L2'),('multiscale_l1','V3: L1')]:
            rows=[r for r in rolling['records'] if r['variant']==variant]
            ax.plot([r['fold'] for r in rows],[r['validation'][metric] for r in rows],'-o',label=label,markersize=4)
        ax.set(xlabel='Rolling validation fold (count)',ylabel=metric.upper()+' (ppm)',xticks=[1,2,3]);ax.legend(fontsize=8)
    fig.suptitle('Only strictly regular ten-minute windows retained',fontsize=10)
    fig.savefig(figdir/'weather_rolling.png',dpi=170);plt.close(fig)
    error=np.abs(final['actual']-final['selected_lightgbm']);worst=int(error.idxmax())
    report={'groups':records,'largest_error':{'date':str(final.loc[worst,'date']),'actual':float(final.loc[worst,'actual']),'predicted':float(final.loc[worst,'selected_lightgbm']),'absolute_error':float(error.loc[worst])},
            'source':'Published final prediction CSVs; grouped by observed change after evaluation, never used as model input.'}
    (ROOT/'task3/results/error_analysis.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report),flush=True)


if __name__=='__main__':main()
