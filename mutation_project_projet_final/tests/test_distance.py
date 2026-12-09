import math

import pytest

from mutation_network import (dice_distance, get_distance, hamming_distance, jaccard_distance,
                              profile_distance, symmetric_difference_distance)

A = {"A1G", "C2T"}
B = {"C2T", "G3A"}


def test_identical_profiles():
    assert symmetric_difference_distance(A, set(A)) == 0
    assert jaccard_distance(A, set(A)) == 0.0
    assert dice_distance(A, set(A)) == 0.0


def test_completely_different_profiles():
    other = {"T9C", "G8A"}
    assert symmetric_difference_distance(A, other) == 4
    assert jaccard_distance(A, other) == 1.0
    assert dice_distance(A, other) == 1.0


def test_empty_profiles():
    assert symmetric_difference_distance(set(), set()) == 0
    assert jaccard_distance(set(), set()) == 0.0          # deux profils vides = identiques
    assert dice_distance(set(), set()) == 0.0
    assert symmetric_difference_distance(set(), A) == 2
    assert jaccard_distance(set(), A) == 1.0
    assert dice_distance(set(), A) == 1.0


def test_one_mutation():
    assert symmetric_difference_distance({"A1G"}, set()) == 1
    assert symmetric_difference_distance({"A1G"}, {"A1G"}) == 0
    assert jaccard_distance({"A1G"}, {"A1G", "C2T"}) == pytest.approx(0.5)


def test_known_values():
    assert symmetric_difference_distance(A, B) == 2
    assert jaccard_distance(A, B) == pytest.approx(1 - 1 / 3)
    assert dice_distance(A, B) == pytest.approx(1 - 2 / 4)


def test_symmetry_and_default_alias():
    for f in (symmetric_difference_distance, jaccard_distance, dice_distance):
        assert f(A, B) == f(B, A)
    assert profile_distance is symmetric_difference_distance     # nom historique conservé


def test_jaccard_triangle_inequality_random():
    import random
    rng = random.Random(0)
    universe = [f"A{i}G" for i in range(8)]
    for _ in range(200):
        x, y, z = (set(rng.sample(universe, rng.randint(0, 8))) for _ in range(3))
        assert jaccard_distance(x, z) <= jaccard_distance(x, y) + jaccard_distance(y, z) + 1e-12


@pytest.mark.parametrize("f", [symmetric_difference_distance, jaccard_distance, dice_distance])
def test_invalid_inputs(f):
    with pytest.raises(TypeError):
        f("A1G", {"A1G"})            # une chaîne n'est pas un profil
    with pytest.raises(TypeError):
        f(None, set())
    with pytest.raises(TypeError):
        f(["A1G"], ["A1G"])


def test_hamming():
    assert hamming_distance("ACGT", "ACGT") == 0
    assert hamming_distance("ACGT", "TGCA") == 4
    assert hamming_distance("", "") == 0
    with pytest.raises(ValueError):
        hamming_distance("ACG", "ACGT")      # l'ancienne version tronquait en silence


def test_get_distance():
    assert get_distance("jaccard") is jaccard_distance
    with pytest.raises(ValueError):
        get_distance("euclid")
