import logging

import pytest

from conftest import HEADER
from mutation_network import DataValidationError, load_dataset, load_profiles


def test_valid_dataset(valid_csv):
    profiles, report = load_dataset(valid_csv)
    assert profiles == {"S1": {"A10G", "C20T"}, "S2": {"A10G"}, "S3": {"T30C"}}
    assert report.rows_read == 4 and report.rows_kept == 4 and not report.has_problems


def test_legacy_function_same_result(valid_csv):
    assert load_profiles(valid_csv) == load_dataset(valid_csv)[0]


def test_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="introuvable"):
        load_dataset(tmp_path / "nope.csv")


def test_missing_columns(write_csv):
    path = write_csv("Sample,Mutation\nS1,A1G\n")
    with pytest.raises(DataValidationError, match="Mutant_Fraction_Percent"):
        load_dataset(path)


def test_empty_file(write_csv):
    with pytest.raises(DataValidationError):
        load_dataset(write_csv(""))
    with pytest.raises(DataValidationError):
        load_dataset(write_csv("Sample,Mutation,Mutant_Fraction_Percent\n"))


def test_missing_values_are_counted(write_csv):
    path = write_csv("Sample,Mutation,Mutant_Fraction_Percent\nS1,A1G,5\nS1,,5\nS2,C2T,\n,A3G,1\n")
    profiles, report = load_dataset(path)
    assert report.issues["missing_value"] == 2
    assert report.issues["missing_or_invalid_sample_id"] == 1
    assert profiles["S1"] == {"A1G"}
    assert profiles["S2"] == set() and "S2" in report.empty_samples      # échantillon conservé, signalé


@pytest.mark.parametrize("value,reason", [("abc", "invalid_frequency"), ("-1", "negative_frequency"),
                                          ("100.5", "frequency_above_100"), ("nan", "missing_value"),
                                          ("inf", "invalid_frequency")])
def test_invalid_frequencies(write_csv, value, reason):
    path = write_csv(f"Sample,Mutation,Mutant_Fraction_Percent\nS1,A1G,5\nS1,C2T,{value}\n")
    profiles, report = load_dataset(path)
    assert report.issues == {reason: 1}
    assert profiles == {"S1": {"A1G"}}


def test_frequency_bounds_accepted(write_csv):
    path = write_csv("Sample,Mutation,Mutant_Fraction_Percent\nS1,A1G,0\nS1,C2T,100\n")
    assert load_dataset(path)[0] == {"S1": {"A1G", "C2T"}}


def test_invalid_mutation_format(write_csv):
    path = write_csv("Sample,Mutation,Mutant_Fraction_Percent\nS1,A1G,5\nS1,hello,5\nS1,A5A,5\nS1,a7g,5\n")
    profiles, report = load_dataset(path)
    assert report.issues == {"invalid_mutation_format": 3} and profiles == {"S1": {"A1G"}}


def test_duplicate_records(write_csv):
    path = write_csv(HEADER + "S1,A,10,G,5.0,A10G\nS1,A,10,G,5.0,A10G\nS1,A,10,G,7.0,A10G\n")
    profiles, report = load_dataset(path)
    assert report.issues["exact_duplicate_row"] == 1
    assert report.issues["conflicting_duplicate_kept_max_frequency"] == 1
    assert profiles == {"S1": {"A10G"}}


def test_label_inconsistent_with_columns_warns_but_keeps(write_csv):
    path = write_csv(HEADER + "S1,A,10,G,5.0,A11G\n")
    profiles, report = load_dataset(path)
    assert report.issues == {"label_differs_from_columns": 1} and profiles == {"S1": {"A11G"}}


def test_min_frequency_keeps_empty_samples(valid_csv):
    profiles, report = load_dataset(valid_csv, min_frequency=50)
    assert profiles == {"S1": set(), "S2": {"A10G"}, "S3": set()}      # plus de suppression silencieuse
    assert report.issues["below_min_frequency"] == 3
    assert set(report.empty_samples) == {"S1", "S3"}
    legacy, rep2 = load_dataset(valid_csv, min_frequency=50, keep_empty_samples=False)
    assert list(legacy) == ["S2"] and set(rep2.dropped_samples) == {"S1", "S3"}


def test_min_frequency_validation(valid_csv):
    for bad in (-1, 101, float("nan")):
        with pytest.raises(ValueError):
            load_dataset(valid_csv, min_frequency=bad)


def test_strict_mode(write_csv):
    path = write_csv("Sample,Mutation,Mutant_Fraction_Percent\nS1,A1G,-5\nS1,C2T,1\n")
    with pytest.raises(DataValidationError, match="strict"):
        load_dataset(path, strict=True)


def test_all_rows_invalid(write_csv):
    path = write_csv("Sample,Mutation,Mutant_Fraction_Percent\nS1,zzz,5\n")
    with pytest.raises(DataValidationError, match="Aucune ligne valide"):
        load_dataset(path)


def test_whitespace_is_stripped(write_csv):
    path = write_csv("Sample,Mutation,Mutant_Fraction_Percent\n S1 , A1G , 5 \n")
    assert load_dataset(path)[0] == {"S1": {"A1G"}}


def test_problems_are_logged(write_csv, caplog):
    path = write_csv("Sample,Mutation,Mutant_Fraction_Percent\nS1,A1G,-5\nS1,C2T,1\n")
    with caplog.at_level(logging.WARNING, logger="mutation_network"):
        load_dataset(path)
    assert "negative_frequency" in caplog.text


def test_real_dataset_is_unchanged_by_validation():
    """Test d'intégration volontaire sur le jeu réel : même résultat que l'ancienne version."""
    from pathlib import Path
    path = Path(__file__).resolve().parents[1] / "data" / "reported_mutations.csv"
    profiles, report = load_dataset(path)
    assert len(profiles) == 12 and sum(map(len, profiles.values())) == 206
    assert not report.has_problems
