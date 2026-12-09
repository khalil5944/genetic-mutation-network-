import pytest

from data_structures import Trie
from mutation_network import MutationTrie


def test_insert_and_exact_search():
    t = Trie()
    assert t.insert("A742G", "S1") is True
    assert t.contains("A742G")
    assert not t.contains("A742")          # un préfixe n'est pas une clé
    assert not t.contains("A742GG")
    assert t.get("A742G") == {"S1"}
    assert len(t) == 1


def test_prefix_search():
    t = Trie()
    for k in ("T911C", "T913C", "T838C", "A742G"):
        t.insert(k)
    assert t.keys_with_prefix("T91") == ["T911C", "T913C"]
    assert t.count_prefix("T") == 3
    assert t.count_prefix("T91") == 2


def test_empty_prefix_returns_everything():
    t = Trie()
    for k in ("B2", "A1", "C3"):
        t.insert(k)
    assert t.keys_with_prefix("") == ["A1", "B2", "C3"]
    assert t.count_prefix("") == 3
    assert Trie().keys_with_prefix("") == []


def test_missing_prefix():
    t = Trie()
    t.insert("A1G")
    assert t.keys_with_prefix("Z") == []
    assert t.count_prefix("Z") == 0
    assert t.search("A1GX") == {}
    assert t.get("nope") == set()


def test_duplicate_mutation():
    t = Trie()
    assert t.insert("A1G", "S1") is True
    assert t.insert("A1G", "S2") is False      # même clé : pas comptée deux fois
    assert len(t) == 1
    assert t.count_prefix("A") == 1
    assert t.get("A1G") == {"S1", "S2"}


def test_key_that_is_prefix_of_another():
    t = Trie()
    t.insert("AB")
    t.insert("ABC")
    assert t.keys_with_prefix("AB") == ["AB", "ABC"]
    assert t.count_prefix("AB") == 2


def test_invalid_keys():
    t = Trie()
    with pytest.raises(ValueError):
        t.insert("")
    with pytest.raises(TypeError):
        t.insert(123)


def test_mutation_trie_label_and_position():
    profiles = {"S1": {"T911C", "A742G"}, "S2": {"T913C", "A742G"}, "S3": set()}
    mt = MutationTrie(profiles)
    assert len(mt) == 3
    assert mt.search("T91") == {"T911C": {"S1"}, "T913C": {"S2"}}
    assert mt.count("T91") == 2 and mt.count("") == 3 and mt.count("Q") == 0
    assert mt.samples_with("A742G") == {"S1", "S2"}
    assert mt.search("zzz") == {}
    assert set(mt.search_position("91")) == {"T911C", "T913C"}      # positions 911 et 913
    assert set(mt.search_position("742")) == {"A742G"}
    assert mt.search_position("5") == {}
