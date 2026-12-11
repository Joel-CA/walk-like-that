"""Bracket transition locations without treating unsampled tails as dense data."""
import numpy as np


def transition_metrics(weights, projection, lower=.4, upper=.9):
    x, y = np.asarray(weights, dtype=float), np.asarray(projection, dtype=float)
    if x.shape != y.shape or x.ndim != 1 or len(x) < 2 or not np.isfinite([x,y]).all() or np.any(np.diff(x) <= 0):
        raise ValueError('Expected finite, strictly ordered weight/projection vectors')
    keep=(x>=lower-1e-9)&(x<=upper+1e-9);x,y=x[keep],y[keep]
    if len(x)<2:raise ValueError('Dense interval contains too few samples')
    result={'max_sampled_slope':float(np.max(np.abs(np.diff(y)/np.diff(x)))),
            'negative_variation':float(np.maximum(-np.diff(y),0).sum()),'crossings':{}}
    for level in (.1,.5,.9):
        intervals=[]
        for i in range(len(x)-1):
            if y[i]<level<=y[i+1]:
                estimate=x[i]+(level-y[i])/(y[i+1]-y[i])*(x[i+1]-x[i])
                intervals.append(dict(lower=float(x[i]),upper=float(x[i+1]),estimate=float(estimate)))
        status='unique' if len(intervals)==1 and y[0]<level and y[-1]>=level else 'ambiguous_or_censored'
        result['crossings'][str(level)]={'status':status,'upward_brackets':intervals}
    a,b=[result['crossings'][str(level)] for level in (.1,.9)]
    result['width_10_90']=None
    if a['status']==b['status']=='unique':
        a,b=a['upward_brackets'][0],b['upward_brackets'][0]
        result['width_10_90']=dict(estimate=b['estimate']-a['estimate'],lower=max(0.,b['lower']-a['upper']),upper=b['upper']-a['lower'])
    return result
