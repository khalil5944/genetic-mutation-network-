"""Fixtures partagées : petits jeux de données synthétiques (les tests ne lisent pas le CSV réel)."""
import pytest


@pytest.fixture
def write_csv(tmp_path):
    """Écrit un CSV dans un dossier temporaire et retourne son chemin."""
    def _write(text, name="data.csv"):
        path = tmp_path / name
        path.write_text(text, encoding="utf-8")
        return path
    return _write


HEADER = "Sample,Reference_Base,Position,Mutant_Base,Mutant_Fraction_Percent,Mutation\n"


@pytest.fixture
def valid_csv(write_csv):
    return write_csv(HEADER +
                     "S1,A,10,G,5.0,A10G\n"
                     "S1,C,20,T,1.5,C20T\n"
                     "S2,A,10,G,99.0,A10G\n"
                     "S3,T,30,C,0.2,T30C\n")
