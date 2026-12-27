"""Strict ten-minute time grids for twelve-observation forecasting windows."""
import numpy as np
from datetime import datetime


def _timestamps(dates):
    values=np.asarray(dates)
    if values.ndim!=1:raise ValueError('Need one-dimensional timestamps')
    if np.issubdtype(values.dtype,np.datetime64):return values.astype('datetime64[s]')
    parsed=[]
    for value in values:
        text=str(value)
        try:date=datetime.fromisoformat(text)
        except ValueError:
            try:date=datetime.strptime(text,'%Y/%m/%d %H:%M')
            except ValueError:date=datetime.strptime(text,'%Y/%m/%d %H:%M:%S')
        if date.tzinfo is not None:raise ValueError('Course timestamps must share one naive local time scale')
        parsed.append(date)
    return np.asarray(parsed,dtype='datetime64[s]')


def regular_window_mask(dates,indices,lookback=12,interval_seconds=600):
    times=_timestamps(dates)
    indices=np.asarray(indices,dtype=int)
    if times.ndim!=1 or np.isnat(times).any():raise ValueError('Need finite one-dimensional timestamps')
    if lookback<1 or interval_seconds<1 or np.any(indices<lookback) or np.any(indices>=len(times)):
        raise ValueError('Invalid window indices or interval')
    bad=np.r_[False,np.diff(times)!=np.timedelta64(interval_seconds,'s')]
    prefix=np.r_[0,np.cumsum(bad,dtype=np.int64)]
    # Check every edge from the earliest observed point through the target.
    return prefix[indices+1]-prefix[indices-lookback+1]==0


def timestamp_audit(dates,indices,lookback=12):
    times=_timestamps(dates);indices=np.asarray(indices,dtype=int)
    seconds=np.diff(times)/np.timedelta64(1,'s');rows=np.flatnonzero(seconds!=600)+1
    mask=regular_window_mask(dates,indices,lookback)
    return {'policy':'Require all12 edges from earliest input through target to be exactly600 seconds; keep original row-based split boundaries and exclude irregular windows.',
            'lookback':lookback,'interval_seconds':600,
            'irregular_steps':[{'row_index':int(i),'previous':str(dates[i-1]),'current':str(dates[i]),'gap_minutes':float(seconds[i-1]/60)} for i in rows],
            'excluded_window_indices':indices[~mask].tolist(),'excluded_window_count':int((~mask).sum())}
