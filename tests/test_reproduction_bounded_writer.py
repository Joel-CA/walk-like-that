"""Pure admission invariants; no filesystem interception is claimed."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts/slurm'))
from reproduction_bounded_writer import AdmissionLedger, AdmissionError, MAX_BYTES


def ledger(**kwargs):
    options = dict(ordinary_limit=1000, control_limit=100, max_entries=20,
                   metadata_charge=10, max_pending=100, control_capability=object())
    options.update(kwargs)
    return AdmissionLedger(**options)


def test_concurrent_append_reservations():
    book = ledger()
    book.create(1)
    def write(_):
        ticket, offset = book.reserve_write(1, 10)
        book.complete(ticket)
        return offset
    with ThreadPoolExecutor(max_workers=8) as workers:
        assert sorted(workers.map(write, range(90))) == list(range(0, 900, 10))
    assert book.snapshot()['used']['ordinary'] == 910
    assert book.snapshot()['pending'] == 0


def test_sparse_overwrite_append_shrink_and_zero_write():
    book = ledger()
    book.create(1)
    for length, offset in [(10, 800), (3, 0), (0, MAX_BYTES)]:
        ticket, _ = book.reserve_write(1, length, offset=offset)
        book.complete(ticket)
    assert book.snapshot()['used']['ordinary'] == 820
    ticket, start = book.reserve_write(1, 5)
    assert start == 810
    book.complete(ticket)
    book.truncate_confirmed(1, 20)
    assert book.snapshot()['used']['ordinary'] == 30


def test_partial_failure_retains_reservation_and_latches():
    book = ledger()
    book.create(1)
    ticket, _ = book.reserve_write(1, 800)
    book.complete(ticket, succeeded=False)
    assert book.snapshot()['used']['ordinary'] == 810
    book.truncate_confirmed(1, 2)
    with pytest.raises(AdmissionError, match='latched'):
        book.reserve_write(1, 1)


def test_replacement_and_open_unlinked_inode():
    book = ledger()
    book.create(1, extent=100)
    book.open(1)
    book.create(2, extent=200)  # Temporary replacement coexists with destination.
    assert book.snapshot()['used']['ordinary'] == 320
    book.unlink_confirmed(1)  # Successful backend atomic replacement.
    assert book.snapshot()['used']['ordinary'] == 320
    book.close(1)
    assert book.snapshot()['used']['ordinary'] == 210
    # Rename of inode 2 to the destination has no accounting effect.


def test_pending_unlinked_inode_retained_until_quiescent():
    book = ledger()
    book.create(1)
    ticket, _ = book.reserve_write(1, 20)
    book.unlink_confirmed(1)
    assert book.snapshot()['used']['ordinary'] == 30
    book.complete(ticket)
    assert book.snapshot()['used']['ordinary'] == 0


def test_pool_denial_is_atomic_and_control_survives():
    cap = object()
    book = ledger(control_capability=cap)
    book.create(1, extent=990)
    with pytest.raises(AdmissionError, match='capacity'):
        book.reserve_write(1, 1)
    assert book.snapshot()['used']['ordinary'] == 1000
    book.create(2, extent=90, capability=cap)
    with pytest.raises(AdmissionError, match='Protected'):
        book.reserve_write(2, 1)
    ticket, _ = book.reserve_write(2, 1, offset=0, capability=cap)
    book.complete(ticket)
    assert book.snapshot()['used']['control'] == 100


@pytest.mark.parametrize('operation', ['pending_shrink', 'growth', 'duplicate', 'entries', 'overflow'])
def test_unsafe_operations_fail_closed(operation):
    book = ledger(max_entries=1)
    book.create(1)
    with pytest.raises(AdmissionError):
        if operation == 'pending_shrink':
            book.reserve_write(1, 10)
            book.truncate_confirmed(1, 0)
        elif operation == 'growth': book.truncate_confirmed(1, 1)
        elif operation == 'duplicate': book.create(1)
        elif operation == 'entries': book.create(2)
        else: book.reserve_write(1, 1, offset=MAX_BYTES)
    assert book.snapshot()['failed']


@pytest.mark.parametrize('value', [-1, True, 1.5, MAX_BYTES + 1])
def test_invalid_arithmetic_rejected_without_mutation(value):
    book = ledger()
    book.create(1)
    before = book.snapshot()
    with pytest.raises(ValueError): book.reserve_write(1, value)
    assert book.snapshot() == before


def test_restart_fails_closed():
    with pytest.raises(AdmissionError, match='reconciliation'):
        ledger(fresh=False)


def test_snapshot_is_detached():
    book = ledger()
    book.snapshot()['used']['ordinary'] = 9999
    assert book.snapshot()['used']['ordinary'] == 0


def test_pending_capacity_and_control_entry_slots_are_isolated():
    cap = object()
    book = ledger(max_entries=1, max_pending=1, control_capability=cap)
    book.create(1)
    book.reserve_write(1, 0)
    with pytest.raises(AdmissionError, match='Pending'):
        book.reserve_write(1, 0)
    book.create(2, capability=cap)
    ticket, _ = book.reserve_write(2, 10, capability=cap)
    book.complete(ticket)
    assert book.snapshot()['used']['control'] == 20


@pytest.mark.parametrize('operation', ['open', 'close', 'unlink_confirmed', 'truncate_confirmed'])
def test_control_cleanup_requires_capability(operation):
    cap = object()
    book = ledger(control_capability=cap)
    book.create(1, extent=20, capability=cap)
    book.open(1, capability=cap)
    with pytest.raises(AdmissionError, match='Protected'):
        getattr(book, operation)(1, *([0] if operation == 'truncate_confirmed' else []))
    assert book.snapshot()['used']['control'] == 30
    book.unlink_confirmed(1, capability=cap)
    book.close(1, capability=cap)
    assert book.snapshot()['used']['control'] == 0


def test_parallel_capacity_never_overcommits():
    book = ledger()
    book.create(1)
    def write(_):
        try:
            ticket, _ = book.reserve_write(1, 11)
            book.complete(ticket)
            return True
        except AdmissionError:
            return False
    with ThreadPoolExecutor(max_workers=8) as workers:
        assert sum(workers.map(write, range(110))) == 90
    assert book.snapshot()['used']['ordinary'] == 1000
    assert book.snapshot()['failed']
