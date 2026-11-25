"""Judge complete multi-output cases without mistaking outputs for calls."""

import copy
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import pytest


spec = spec_from_file_location('exact_replay', Path(__file__).parents[1]/'benchmarks/exact_interface_replay.py')
module = module_from_spec(spec)
spec.loader.exec_module(module)


def fixture():
    plan=[dict(symbol='projection',label='repeat=0',outputs=[{}, {}, {}])]
    judged=[dict(symbol='projection',label='repeat=0',exact=True,cycles=123,
                 outputs=[dict(exact=True,reported=True) for _ in range(3)])]
    return judged,plan


def test_three_exact_outputs_are_one_complete_timed_call():
    assert module.timing_pass(*fixture())
    assert not module.timing_pass([], [])


@pytest.mark.parametrize('mutation', ['missing_output','duplicate_call','missing_timing','mismatch','wrong_case'])
def test_incomplete_or_wrong_call_does_not_pass(mutation):
    judged,plan=fixture()
    if mutation=='missing_output':judged[0]['outputs'].pop()
    elif mutation=='duplicate_call':judged.append(copy.deepcopy(judged[0]))
    elif mutation=='missing_timing':judged[0].pop('cycles')
    elif mutation=='mismatch':judged[0]['outputs'][1]['exact']=False
    else:judged[0]['label']='other'
    assert not module.timing_pass(judged,plan)
