import numpy as np
import pandas as pd
import pytest

from tenderlens import features as F
from tests.conftest import make_awards


def lots_df(rows):
    return pd.DataFrame(rows, columns=["Id", "ProcedureId", "EstimatedValue"])


def sg_df(rows):
    return pd.DataFrame(rows, columns=["Id", "ProcedureId", "LotId"], dtype="float64")


def test_ratio_is_computed_per_lot_and_parent_lot_detected(cfg):
    # lot 10 je "ukupni" (60000 = 18500 + 41500) i nema dodjelu; dodijeljeni su lotovi 11 i 12
    awards = make_awards([{"Id": 11, "ProcedureId": 1, "Value": 18371.79},
                          {"Id": 12, "ProcedureId": 1, "Value": 41490.0}])
    lots = lots_df([(10, 1, 60000.0), (11, 1, 18500.0), (12, 1, 41500.0)])
    sg = sg_df([(1, np.nan, 11), (2, np.nan, 12), (3, np.nan, 12)])
    proc = F.build_features_from_frames(awards, lots, sg, None, cfg)
    row = proc.loc[1]
    assert row["total_estimated_value"] == 120000.0          # zbir uključuje ukupni lot (duplira)
    assert row["lots_have_total_lot"] == 1
    assert row["est_of_awarded_lots"] == pytest.approx(60000.0)
    assert row["ratio_v2"] == pytest.approx((18371.79 + 41490.0) / 60000.0)
    assert row["ratio_v2"] > 0.95                              # NE ≈ 0.5
    assert row["supplier_group_count_v2"] == 3                 # grupe vezane preko LotId
    assert row["offers_per_lot"] == pytest.approx(1.0)


def test_single_lot_has_no_total_lot(cfg):
    awards = make_awards([{"Id": 20, "ProcedureId": 2, "Value": 900.0}])
    proc = F.build_features_from_frames(awards, lots_df([(20, 2, 1000.0)]), sg_df([]), None, cfg)
    assert proc.loc[2, "lots_have_total_lot"] == 0
    assert proc.loc[2, "ratio_v2"] == pytest.approx(0.9)


def test_placeholder_estimate_is_flagged_not_modelled(cfg):
    awards = make_awards([{"Id": 30, "ProcedureId": 3, "Value": 109395.72}])
    proc = F.build_features_from_frames(awards, lots_df([(30, 3, 0.01)]), sg_df([]), None, cfg)
    # procjena 0.01 -> ne ulazi u odnos (lot_est > 0 ali <= 1 je placeholder)
    assert proc.loc[3, "dq_implausible_ratio"] == 1
    assert np.isnan(proc.loc[3, "ratio_v2_L"])


def test_direct_agreements_cap_and_near_cap(cfg):
    rows, pid = [], 100
    for value, n in ((100.0, 50), (6000.0, 50), (5950.0, 10)):
        for _ in range(n):
            rows.append({"Id": pid, "ProcedureId": pid, "Value": value, "ProcedureType": "DirectAgreement"})
            pid += 1
    awards = make_awards(rows)
    proc = F.build_features_from_frames(awards, lots_df([]), sg_df([]), None, cfg)
    d = proc[proc["regime"] == "direct"]
    assert len(d) == 110 and d["direct_cap"].iloc[0] == pytest.approx(6000.0)
    assert d.loc[d["total_award_value"] == 5950.0, "near_cap"].eq(1).all()
    assert d.loc[d["total_award_value"] == 100.0, "near_cap"].eq(0).all()
    assert d["auth_year_near_cap_share"].iloc[0] == pytest.approx(60 / 110)
    assert d["auth_direct_share_among_awarded"].iloc[0] == pytest.approx(1.0)


def test_days_only_for_competitive_and_clipped(cfg):
    awards = make_awards([
        {"Id": 1, "ProcedureId": 1, "Value": 100.0, "ProcedureType": "DirectAgreement"},
        {"Id": 2, "ProcedureId": 2, "Value": 100.0, "ProcedureType": "OpenProcedure"},
        {"Id": 3, "ProcedureId": 3, "Value": 100.0, "ProcedureType": "OpenProcedure"}])
    procedures = pd.DataFrame({"Id": [1, 2, 3],
                               "Announced": ["2023-06-01T00:00:00Z", "2023-03-11T00:00:00Z", "2019-01-01T00:00:00Z"],
                               "Status": ["x", "y", "z"]})
    proc = F.build_features_from_frames(awards, lots_df([]), sg_df([]), procedures, cfg)
    assert np.isnan(proc.loc[1, "days_announce_to_contract_v2"])         # direktni: preskoči
    assert proc.loc[1, "days_announce_to_contract"] < 0                   # objava poslije ugovora
    assert proc.loc[2, "days_announce_to_contract_v2"] == 60
    assert proc.loc[3, "days_announce_to_contract_v2"] == 365             # clip


def test_extreme_values_are_flagged_and_excluded(cfg):
    awards = make_awards([{"Id": 1, "ProcedureId": 1, "Value": 4.4e12},
                          {"Id": 2, "ProcedureId": 2, "Value": 500.0}])
    proc = F.build_features_from_frames(awards, lots_df([]), sg_df([]), None, cfg)
    assert proc.loc[1, ["flag_extreme_value", "exclude_from_training"]].tolist() == [1, 1]
    assert proc.loc[2, "exclude_from_training"] == 0
    assert proc.index.is_unique
