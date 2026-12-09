"""Feature tabela na nivou postupka (jedan red = jedan ProcedureId s bar jednom dodjelom).

Koraci (redoslijed je bitan):
  prepare_awards -> aggregate_awards -> add_lot_features -> add_regime_and_cap
  -> add_procedure_fields -> add_transforms

Ključna otkrića iz analize podataka koja su ugrađena ovdje:
  * awards.Id == lots.Id (dodjela je po lotu), pa se odnos ugovoreno/procijenjeno računa NA NIVOU LOTA;
    u lots postoji i "ukupni" lot (= zbir ostalih), zbog čega je zbir svih procjena duplo veći (lažni odnos 0.5);
  * suppliergroups je uglavnom vezan preko LotId (ProcedureId je skoro uvijek prazan);
  * 85% postupaka su direktni sporazumi; prag je ~6.000 KM, pa se mjeri "tik ispod praga";
  * trajanje objava->ugovor ima smisla samo za konkurentske postupke;
  * placeholder vrijednosti (<= 1 KM) i jedinične cijene kao procjena daju nevjerodostojne odnose.
Imena kolona s sufiksom _v2 zadržana su radi kontinuiteta s ranijim fajlovima na Driveu.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from .io import read_table
from .text import normalize_text

log = logging.getLogger(__name__)

AWARD_COLUMNS = [
    "Id", "ProcedureId", "ProcedureName", "ProcedureType", "ContractType", "ContractCategoryName",
    "ContractingAuthorityId", "ContractingAuthorityAdministrativeUnitType", "Value", "ContractDate",
    "NumberOfReceivedOffers", "NumberOfAcceptableOffers", "LowestAcceptableOfferValue",
    "HighestAcceptableOfferValue", "HasLots", "IsAuctionOnline", "IsJointProcurement", "IsMasterAgreement",
    "IsOnBehalfProcurement", "IsDefenseAndSecurity", "EuFundsUsed", "CompletedWithNegotiation",
    "LegalRemediesUsed",
]
NUMERIC_AWARD = ["Value", "NumberOfReceivedOffers", "NumberOfAcceptableOffers",
                 "LowestAcceptableOfferValue", "HighestAcceptableOfferValue"]
FIRST_COLUMNS = [  # LegalRemediesUsed je namjerno izostavljen: koristi se samo kao slaba oznaka (labels.py)
    "ProcedureType", "ContractType", "ContractCategoryName", "ContractingAuthorityId",
    "ContractingAuthorityAdministrativeUnitType", "HasLots", "IsAuctionOnline", "IsJointProcurement",
    "IsMasterAgreement", "IsOnBehalfProcurement", "IsDefenseAndSecurity", "EuFundsUsed",
    "CompletedWithNegotiation",
]
MONEY = ["total_award_value", "max_award_value", "min_award_value", "total_estimated_value",
         "lowest_offer", "highest_offer"]
COUNTS = ["award_records", "avg_received_offers", "max_received_offers", "avg_acceptable_offers",
          "lot_count", "supplier_group_count_v2", "auth_n_procedures_with_awards", "offers_per_lot"]
RATIO = "ratio_v2"
DIRECT = "DirectAgreement"
COMPETITIVE = ["OpenProcedure", "RestrictedProcedure", "CompetitiveRequest"]


def to_naive_datetime(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s, errors="coerce", utc=True).dt.tz_localize(None)


def prepare_awards(df: pd.DataFrame) -> pd.DataFrame:
    """Dopuni nedostajuće kolone, pretvori tipove, dodaj name_clean (original ostaje)."""
    df = df.copy()
    for c in AWARD_COLUMNS:
        if c not in df.columns:
            df[c] = np.nan
    for c in NUMERIC_AWARD:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["ContractDate"] = to_naive_datetime(df["ContractDate"])
    df["name_clean"] = df["ProcedureName"].map(normalize_text)
    return df


def load_awards(tables) -> pd.DataFrame:
    return prepare_awards(read_table(tables, "awards_clean", AWARD_COLUMNS))


def aggregate_awards(awards: pd.DataFrame) -> pd.DataFrame:
    g = awards.groupby("ProcedureId")
    proc = pd.DataFrame({
        "award_records": g.size(),
        "total_award_value": g["Value"].sum(min_count=1),
        "max_award_value": g["Value"].max(),
        "min_award_value": g["Value"].min(),
        "avg_received_offers": g["NumberOfReceivedOffers"].mean(),
        "max_received_offers": g["NumberOfReceivedOffers"].max(),
        "avg_acceptable_offers": g["NumberOfAcceptableOffers"].mean(),
        "lowest_offer": g["LowestAcceptableOfferValue"].min(),
        "highest_offer": g["HighestAcceptableOfferValue"].max(),
        "first_contract_date": g["ContractDate"].min(),
        "last_contract_date": g["ContractDate"].max(),
        "name_clean": g["name_clean"].first(),
    })
    for c in FIRST_COLUMNS:
        proc[c] = g[c].first()
    proc.index.name = "ProcedureId"
    d = proc["first_contract_date"]
    proc["year"] = d.dt.year
    proc["month"] = d.dt.month
    proc["dow"] = d.dt.dayofweek
    proc["is_year_end"] = (proc["month"] == 12).astype("int8")
    proc["offer_spread"] = np.where(
        proc["highest_offer"] > 0, (proc["highest_offer"] - proc["lowest_offer"]) / proc["highest_offer"], np.nan)
    proc["exactly_one_offer_reported"] = (proc["avg_received_offers"] == 1).astype("int8")
    proc["zero_offers_reported"] = (proc["avg_received_offers"] == 0).astype("int8")
    return proc


def add_lot_features(proc: pd.DataFrame, awards: pd.DataFrame, lots: pd.DataFrame,
                     suppliergroups: pd.DataFrame) -> pd.DataFrame:
    """Lotovi, ponude (grupe ponuđača) i odnos ugovoreno/procijenjeno na nivou lota."""
    proc = proc.copy()
    lots = lots.copy()
    for c in ("Id", "ProcedureId", "EstimatedValue"):
        lots[c] = pd.to_numeric(lots[c], errors="coerce")

    lg = lots.groupby("ProcedureId")["EstimatedValue"]
    cnt, mx, sm = lg.size(), lg.max(), lg.sum(min_count=1)
    proc["lot_count"] = cnt.reindex(proc.index).fillna(0).astype("int32")
    proc["total_estimated_value"] = sm.reindex(proc.index)
    proc["estimated_value_count"] = lg.count().reindex(proc.index).fillna(0).astype("int32")
    # "ukupni" lot: najveći lot ≈ zbir ostalih (zbog njega je zbir procjena dvostruko veći)
    has_total = (cnt > 1) & (((sm - mx) - mx).abs() <= 0.01 * mx)
    proc["lots_have_total_lot"] = has_total.astype(bool).reindex(proc.index, fill_value=False).astype("int8")

    # grupa ponuđača = jedna ponuda za jedan lot; ProcedureId je skoro uvijek prazan, pa ide preko LotId
    sg = suppliergroups.merge(
        lots[["Id", "ProcedureId"]].rename(columns={"Id": "LotId", "ProcedureId": "ProcId_lot"}),
        on="LotId", how="left")
    sg["ProcId_full"] = sg["ProcedureId"].fillna(sg["ProcId_lot"])
    sgg = sg.dropna(subset=["ProcId_full"]).groupby("ProcId_full")["Id"].nunique()
    sgg.index = sgg.index.astype("int64")
    proc["supplier_group_count_v2"] = sgg.reindex(proc.index).fillna(0).astype("int32")
    proc["offers_per_lot"] = proc["supplier_group_count_v2"] / proc["lot_count"].clip(lower=1)

    # odnos ugovoreno/procijenjeno: awards.Id == lots.Id; samo dodijeljeni lotovi s poznatom procjenom > 0
    la = awards[["Id", "ProcedureId", "Value"]].merge(
        lots[["Id", "EstimatedValue"]].rename(columns={"EstimatedValue": "lot_est"}), on="Id", how="left")
    known = la["lot_est"] > 0
    la["val_known"] = la["Value"].where(known)
    la["est_known"] = la["lot_est"].where(known)
    la["ratio"] = la["val_known"] / la["est_known"]
    la["over"] = (la["ratio"] > 1.0).astype("int32")
    gl = la.groupby("ProcedureId")
    est = gl["est_known"].sum(min_count=1)
    val = gl["val_known"].sum(min_count=1)
    proc["est_of_awarded_lots"] = est.reindex(proc.index)
    proc[RATIO] = (val / est).reindex(proc.index)
    proc["ratio_lot_max"] = gl["ratio"].max().reindex(proc.index)
    proc["ratio_lot_min"] = gl["ratio"].min().reindex(proc.index)
    proc["n_lots_over_estimate"] = gl["over"].sum().reindex(proc.index)
    return proc


def add_regime_and_cap(proc: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Režim postupka, procjena praga direktnih sporazuma i obrasci naručioca."""
    th = cfg["thresholds"]
    proc = proc.copy()
    proc["regime"] = np.select(
        [proc["ProcedureType"] == DIRECT, proc["ProcedureType"].isin(COMPETITIVE)],
        ["direct", "competitive"], default="negotiated_other")
    proc["value_le_1"] = (proc["total_award_value"] <= th["placeholder_value"]).astype("int8")

    is_direct = proc["regime"] == "direct"
    ok = proc["total_award_value"].between(th["cap_value_min"], th["cap_value_max"])
    cap = proc[is_direct & ok].groupby("ContractType")["total_award_value"].quantile(th["cap_quantile"])
    log.info("Procijenjeni prag direktnih sporazuma po vrsti ugovora: %s", cap.to_dict())
    proc["direct_cap"] = proc["ContractType"].map(cap).where(is_direct)
    proc["cap_ratio"] = proc["total_award_value"] / proc["direct_cap"]
    proc["near_cap"] = proc["cap_ratio"].between(th["near_cap_low"], 1.0).astype("int8")

    keys = ["ContractingAuthorityId", "year"]
    nc = proc["near_cap"].where(is_direct)
    grp = nc.groupby([proc[k] for k in keys])
    proc["auth_year_direct_n"] = grp.transform("count")
    proc["auth_year_near_cap_share"] = grp.transform("mean")

    ca = proc.groupby("ContractingAuthorityId")
    proc["auth_n_procedures_with_awards"] = ca["award_records"].transform("size")
    proc["auth_direct_share_among_awarded"] = is_direct.astype(float).groupby(proc["ContractingAuthorityId"]).transform("mean")
    return proc


def add_procedure_fields(proc: pd.DataFrame, procedures: pd.DataFrame | None, cfg: dict) -> pd.DataFrame:
    """Polja iz procedures_clean + trajanje objava->ugovor (samo konkurentski postupci).

    BidderCount (samo OneBidder/MultipleBidders) i HasComplaint (konstanta) namjerno nisu uključeni.
    """
    th = cfg["thresholds"]
    proc = proc.copy()
    want = ["Id", "Status", "AwardCriterion", "Announced", "BiddingInvitationType", "IsCentralizedProcurement"]
    if procedures is not None and "Id" in procedures.columns:
        pc = procedures[[c for c in want if c in procedures.columns]].drop_duplicates("Id").set_index("Id")
        pc.index.name = "ProcedureId"
        pc = pc.add_prefix("p_")
        proc = proc.drop(columns=[c for c in pc.columns if c in proc.columns]).join(pc, how="left")
    if "p_Announced" in proc.columns:
        days = (proc["first_contract_date"] - to_naive_datetime(proc["p_Announced"])).dt.days
    else:
        days = pd.Series(np.nan, index=proc.index)
    proc["days_announce_to_contract"] = days
    # kod direktnih sporazuma se objava radi poslije ugovora (negativne vrijednosti su normalne)
    proc["days_announce_to_contract_v2"] = days.where(proc["regime"] != "direct").clip(
        th["days_clip_low"], th["days_clip_high"])
    return proc


def log_only(s: pd.Series) -> pd.Series:
    """log1p bez clippinga (rep distribucije ostaje); negativne vrijednosti postaju NaN."""
    x = pd.to_numeric(s, errors="coerce")
    return np.log1p(x.where(x >= 0))


def add_transforms(proc: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    th = cfg["thresholds"]
    proc = proc.copy()

    r = proc[RATIO]
    proc["dq_implausible_ratio"] = (
        (r < th["ratio_min"]) | (r > th["ratio_max"])
        | (r.notna() & ((proc["total_award_value"] <= th["placeholder_value"])
                        | (proc["est_of_awarded_lots"] <= th["placeholder_value"])))
    ).astype("int8")

    proc["flag_extreme_value"] = (proc["total_award_value"] > th["extreme_value"]).astype("int8")
    proc["flag_extreme_offers"] = (proc["max_received_offers"] > th["extreme_offers"]).astype("int8")
    proc["flag_extreme_estimate"] = (proc["total_estimated_value"] > th["extreme_estimate"]).astype("int8")
    proc["flag_extreme_ratio"] = (r > th["ratio_max"]).astype("int8")
    proc["exclude_from_training"] = (
        (proc["flag_extreme_value"] == 1) | (proc["flag_extreme_offers"] == 1)
        | (proc["flag_extreme_estimate"] == 1)).astype("int8")

    for c in MONEY + COUNTS:
        proc[c + "_L"] = log_only(proc[c])
    proc[RATIO + "_L"] = log_only(r.where(proc["dq_implausible_ratio"] == 0))
    proc["offer_spread_c"] = proc["offer_spread"].clip(0, 1)

    for c in MONEY + [RATIO]:
        proc[c + "_missing"] = proc[c + "_L"].isna().astype("int8")
    proc["offer_spread_missing"] = proc["offer_spread"].isna().astype("int8")

    proc["segment"] = (proc["ProcedureType"].fillna("Unknown").astype(str) + "|"
                       + proc["ContractType"].fillna("Unknown").astype(str) + "|"
                       + proc["year"].astype("Int64").astype(str))
    return proc


def build_features_from_frames(awards: pd.DataFrame, lots: pd.DataFrame, suppliergroups: pd.DataFrame,
                               procedures: pd.DataFrame | None, cfg: dict) -> pd.DataFrame:
    proc = aggregate_awards(awards)
    proc = add_lot_features(proc, awards, lots, suppliergroups)
    proc = add_regime_and_cap(proc, cfg)
    proc = add_procedure_fields(proc, procedures, cfg)
    return add_transforms(proc, cfg)
