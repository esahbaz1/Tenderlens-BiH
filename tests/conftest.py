"""Pomoćne funkcije za testove: male sintetičke tabele (bez mreže i bez pravih podataka)."""
import numpy as np
import pandas as pd
import pytest

from tenderlens.config import load_config
from tenderlens.features import prepare_awards
from tenderlens.io import find_tables


@pytest.fixture
def cfg():
    return load_config(None)


def make_awards(rows):
    """rows: lista dict-ova s bar Id, ProcedureId, Value; ostalo se dopunjava."""
    base = {"ProcedureName": "nabavka", "ProcedureType": "OpenProcedure", "ContractType": "Goods",
            "ContractingAuthorityId": 1, "ContractDate": "2023-05-10", "NumberOfReceivedOffers": 2}
    return prepare_awards(pd.DataFrame([{**base, **r} for r in rows]))


def write_tables(tmp_path, **frames):
    for name, df in frames.items():
        df.to_parquet(tmp_path / f"{name}.parquet", index=False)
    return tmp_path


def build_tables(tmp_path):
    # naručilac 1 -> ponuđač 10 (3 dodjele), ponuđač 11 (1 dodjela); dodjela Id == LotId
    awards = pd.DataFrame({
        "Id": [1, 2, 3, 4], "ProcedureId": [101, 102, 103, 104], "ContractingAuthorityId": [1, 1, 1, 1],
        "Value": [100.0, 200.0, 300.0, 400.0],
        "ContractDate": ["2022-01-01", "2022-02-01", "2022-03-01", "2022-04-01"],
        "LegalRemediesUsed": [False, True, False, False]})
    sg = pd.DataFrame({"Id": [1, 2, 3, 4, 5], "IsAwarded": [True, True, True, True, False],
                       "LotId": [1, 2, 3, 4, 4], "ProcedureId": [np.nan] * 5})
    links = pd.DataFrame({"SupplierGroupId": [1, 2, 3, 4, 5], "SupplierId": [10, 10, 10, 11, 12],
                          "IsLead": [True] * 5})
    sup = pd.DataFrame({"Id": [10, 11, 12], "EstablishmentYear": [2021, 1990, 2000],
                        "IsForeign": [False, True, False], "PersonalityType": ["JuridicalPerson"] * 3,
                        "CityName": ["TUZLA", "ZENICA", "TUZLA"]})
    ca = pd.DataFrame({"Id": [1], "CityName": ["Tuzla"]})
    term = pd.DataFrame({"Id": [1], "ProcedureId": [103]})
    write_tables(tmp_path, awards_clean=awards, suppliergroups_clean=sg, suppliergroupsupplierlinks_clean=links,
                 suppliers_clean=sup, contractingauthorities_clean=ca, terminations_clean=term)
    return find_tables(tmp_path)
