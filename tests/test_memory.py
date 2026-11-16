from servepat.datasets import memory_dataset
from servepat.embed import HashingEmbedder
from servepat.memory import FullHistoryMemory, SlidingWindowMemory, SummaryBufferMemory, VectorRecallMemory


def _fill(m, n_filler):
    m.add("user", "My dog's name is Rex.")
    m.add("assistant", "Noted.")
    for i in range(n_filler):
        m.add("user", f"Tell me a fun fact about topic{i}.")
        m.add("assistant", "Here is one.")
    return m


def test_full_history_keeps_everything():
    assert "Rex" in _fill(FullHistoryMemory(), 30).context()


def test_window_forgets_old_facts():
    m = _fill(SlidingWindowMemory(max_messages=4), 10)
    assert "Rex" not in m.context()
    assert m.context().count("\n") == 3


def test_summary_keeps_scored_fact():
    m = _fill(SummaryBufferMemory(recent_messages=4, summary_budget=40), 10)
    assert "Rex" in m.context()
    assert "Summary of earlier conversation" in m.context()


def test_vector_recall_finds_relevant_turn_with_small_prompt():
    full = _fill(FullHistoryMemory(), 20).context()
    m = _fill(VectorRecallMemory(HashingEmbedder(), k=1, recent_messages=2), 20)
    ctx = m.context("What is my dog's name?")
    assert "Rex" in ctx
    assert len(ctx) < len(full) / 4


def test_memory_dataset_distances():
    ds = memory_dataset(distances=(1, 5), per_distance=3)
    assert [d.distance for d in ds] == [1, 1, 1, 5, 5, 5]
    assert all(len(d.turns) == d.distance for d in ds)
    assert all(d.answer in d.turns[0] for d in ds)
