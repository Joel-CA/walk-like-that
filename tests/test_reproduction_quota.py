import importlib.util
from pathlib import Path
import pytest

spec=importlib.util.spec_from_file_location('account_limits',Path(__file__).parents[1]/'scripts/reproduction_loop/account_limits.py')
quota=importlib.util.module_from_spec(spec);spec.loader.exec_module(quota)


def snapshot(short=55,weekly=10):
    return {'codex':{'windows':[
        dict(used_percent=short,duration_minutes=300,resets_at=2000),
        dict(used_percent=weekly,duration_minutes=10080,resets_at=9000)],'limit_reached_type':None}}


def test_real_windows_not_local_token_counts():
    result=quota.decision(snapshot(),now=1000)
    assert result['wake_at']==0
    assert [w['remaining_percent'] for w in result['windows']]==[45,90]


def test_both_windows_must_have_capacity():
    assert quota.decision(snapshot(96,10),now=1000)['wake_at']==2030
    assert quota.decision(snapshot(20,99),now=1000)['wake_at']==9030
    assert quota.decision(snapshot(96,99),now=1000)['wake_at']==9030
    assert quota.decision(snapshot(96,10),now=3000)['wake_at']==3300


def test_missing_bucket_windows_and_unknown_limits_fail_closed():
    with pytest.raises(ValueError):quota.decision(snapshot(),bucket='unknown')
    with pytest.raises(ValueError):quota.decision({'codex':{'windows':[]}})
    data=snapshot();data['codex']['windows'][0]['resets_at']=None
    with pytest.raises(ValueError):quota.decision(data)
    data=snapshot();data['codex']['limit_reached_type']='credits'
    with pytest.raises(ValueError):quota.decision(data)
