import pytest

from data_structures import UnionFind


def test_initial_sets():
    uf = UnionFind("abcd")
    assert len(uf) == 4 and uf.n_sets == 4
    assert all(uf.find(x) == x for x in "abcd")
    assert not uf.connected("a", "b")


def test_union_and_find():
    uf = UnionFind("abcd")
    assert uf.union("a", "b") is True
    assert uf.connected("a", "b")
    assert uf.n_sets == 3
    uf.union("c", "d")
    uf.union("a", "c")
    assert uf.n_sets == 1
    assert len({uf.find(x) for x in "abcd"}) == 1


def test_repeated_union_is_rejected():
    uf = UnionFind("abc")
    assert uf.union("a", "b")
    assert not uf.union("a", "b")       # déjà ensemble
    assert not uf.union("b", "a")
    assert uf.successful_unions == 1 and uf.failed_unions == 2 and uf.union_calls == 3
    assert uf.n_sets == 2


def test_unknown_element():
    with pytest.raises(KeyError):
        UnionFind("ab").find("z")


def test_invalid_option():
    with pytest.raises(ValueError):
        UnionFind("ab", union_by="magic")


def test_path_compression_flattens_path():
    # Sans union par rang, union(i+1, i) rattache l'ancienne racine sous i+1 : on obtient une chaîne
    uf = UnionFind(range(6), union_by="none", path_compression=False)
    for i in range(5):
        uf.union(i + 1, i)
    assert uf.height(0) == 5                      # chaîne de 5 liens : 0 -> 1 -> 2 -> 3 -> 4 -> 5
    uf.path_compression = True
    root = uf.find(0)
    assert root == 5
    assert uf.height(0) == 1                      # après compression : lien direct vers la racine
    assert all(uf.height(x) <= 1 for x in range(6))


def test_path_compression_reduces_total_steps():
    def total_steps(compress):
        uf = UnionFind(range(200), union_by="none", path_compression=compress)
        for i in range(199):
            uf.union(i + 1, i)                     # chaîne
        uf.reset_counters()
        for _ in range(5):
            for x in range(200):
                uf.find(x)
        return uf.parent_steps
    assert total_steps(True) < total_steps(False) / 10


def test_union_by_rank_keeps_trees_shallow():
    n = 64
    uf = UnionFind(range(n), union_by="rank", path_compression=False)
    step = 1
    while step < n:                       # fusions « équilibrées »
        for i in range(0, n, 2 * step):
            uf.union(i, i + step)
        step *= 2
    assert max(uf.height(x) for x in range(n)) <= 6      # ≤ log2(64)
    assert uf.rank[uf.find(0)] == 6


def test_union_by_size_keeps_sizes():
    uf = UnionFind(range(6), union_by="size")
    uf.union(0, 1)
    uf.union(2, 3)
    uf.union(0, 2)
    root = uf.find(0)
    assert uf.size[root] == 4
    uf.union(4, 0)        # le petit ensemble {4} doit passer sous la grande racine
    assert uf.find(4) == uf.find(0) == root
    assert uf.size[root] == 5


def test_counters_are_exact():
    uf = UnionFind("abc")
    uf.union("a", "b")             # 1 union = 2 find
    assert (uf.find_calls, uf.union_calls) == (2, 1)
    uf.find("a")
    uf.connected("a", "c")         # 2 find
    assert uf.find_calls == 5
    uf.reset_counters()
    assert uf.stats() == dict(find_calls=0, union_calls=0, successful_unions=0, failed_unions=0, parent_steps=0)


def test_sets_listing():
    uf = UnionFind("abcde")
    uf.union("a", "b")
    uf.union("d", "e")
    groups = sorted(sorted(g) for g in uf.sets())
    assert groups == [["a", "b"], ["c"], ["d", "e"]]
