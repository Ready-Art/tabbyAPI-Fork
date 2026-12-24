"""CPU test: fork generator enqueue rejects jobs once closing (exllamav3 #712).

Binds the REAL ExLlamaV2ForkGeneratorAsync.enqueue to a minimal object (bypassing
__init__) and verifies the _closed guard + normal queue routing + reservation
consumption. Run on the rig: CUDA_VISIBLE_DEVICES= python tests/test_fork_enqueue_closed.py
"""
import os
import sys
import asyncio
import queue as _thread_queue
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from backends.exllamav2.fork_generator import ExLlamaV2ForkGeneratorAsync as G


def make(closed, max_batch):
    g = object.__new__(G)
    g._closed = closed
    g.max_batch = max_batch
    g._admission_reservations = {}
    g._bq = _thread_queue.Queue()
    g._queue = asyncio.Queue()
    return g


def job(ident=None):
    return types.SimpleNamespace(identifier=ident)


def test_closed_rejects():
    for mb in (1, 4):
        g = make(True, mb)
        try:
            G.enqueue(g, job())
            raise AssertionError("enqueue accepted a job after close")
        except RuntimeError as e:
            assert "closed" in str(e).lower(), str(e)
        assert g._queue.qsize() == 0 and g._bq.qsize() == 0


def test_open_routes_scalar_queue():
    g = make(False, 1)
    j = job()
    G.enqueue(g, j)
    assert g._queue.qsize() == 1 and g._bq.qsize() == 0
    assert g._queue.get_nowait() is j


def test_open_routes_batch_queue():
    g = make(False, 4)
    j = job()
    G.enqueue(g, j)
    assert g._bq.qsize() == 1 and g._queue.qsize() == 0
    assert g._bq.get_nowait() is j


def test_reservation_consumed():
    g = make(False, 1)
    g._admission_reservations["req"] = (0.0, 2)
    G.enqueue(g, job("req-0"))
    assert g._admission_reservations["req"][1] == 1
    G.enqueue(g, job("req-1"))
    assert "req" not in g._admission_reservations  # last choice pops it


if __name__ == "__main__":
    test_closed_rejects()
    test_open_routes_scalar_queue()
    test_open_routes_batch_queue()
    test_reservation_consumed()
    print("test_fork_enqueue_closed: ALL PASS")