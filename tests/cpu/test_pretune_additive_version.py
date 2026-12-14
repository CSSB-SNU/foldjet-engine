"""The pretuner's merge keeps a table's version when it only adds keys at new widths (no lookup of the old table can change)."""

from foldjet_engine.kernels._pretune import _changes_selection

OLD = {
    "op_a": {"bfloat16|M=640,N=128": [{"kwargs": {"BM": 64}}], "bfloat16|M=1280,N=128": [{"kwargs": {"BM": 128}}]},
    "op_b": {"float32|B=1,L=256,CZ=384,CH=384,DIR=0,MASK=2": [{"kwargs": {"t": 1}}]},
}


def _copy(d):
    return {op: dict(t) for op, t in d.items()}


def test_identical_tables_change_nothing():
    assert not _changes_selection(OLD, _copy(OLD))


def test_new_width_keys_keep_selection():
    new = _copy(OLD)
    new["op_a"]["bfloat16|M=640,N=448"] = [{"kwargs": {"BM": 32}}]
    new["op_b"]["float32|B=1,L=256,CZ=448,CH=448,DIR=0,MASK=2"] = [{"kwargs": {"t": 2}}]
    new["op_c"] = {"bfloat16|M=640,N=320": [{"kwargs": {"BM": 64}}]}
    assert not _changes_selection(OLD, new)


def test_changed_entry_changes_selection():
    new = _copy(OLD)
    new["op_a"]["bfloat16|M=640,N=128"] = [{"kwargs": {"BM": 32}}]
    assert _changes_selection(OLD, new)


def test_new_bucket_of_an_existing_width_changes_selection():
    new = _copy(OLD)
    new["op_a"]["bfloat16|M=2560,N=128"] = [{"kwargs": {"BM": 256}}]  # a nearest lookup at M=4096, N=128 would now pick it
    assert _changes_selection(OLD, new)
    new = _copy(OLD)
    new["op_b"]["float32|B=1,L=512,CZ=384,CH=384,DIR=0,MASK=2"] = [{"kwargs": {"t": 3}}]
    assert _changes_selection(OLD, new)


def test_other_dtype_or_flags_is_a_new_group():
    new = _copy(OLD)
    new["op_a"]["float32|M=640,N=128"] = [{"kwargs": {"BM": 64}}]
    assert not _changes_selection(OLD, new)
