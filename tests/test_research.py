import ast

import pandas as pd

from tenderlens.research import model_table, run


def write(tmp_path, name, **cols):
    pd.DataFrame(cols).to_parquet(tmp_path / f"{name}_clean.parquet", index=False)


def test_model_table(tmp_path):
    write(tmp_path, "procedures", Id=[1, 2], Type=["OpenProcedure", "DirectAgreement"], Status=["Completed"] * 2,
          ContractingAuthorityId=[7, 7], Announced=["2024-01-01T10:00:00Z"] * 2, HasLots=[True, False],
          HasComplaint=[False, True])
    write(tmp_path, "awards", ProcedureId=[1, 1], ProcedureType=["OpenProcedure"] * 2, Value=[100.0, 50.0],
          ContractDate=["2024-02-01", "2024-03-01"], NumberOfReceivedOffers=[2, 4], NumberOfAcceptableOffers=[2, 3])
    write(tmp_path, "lots", Id=[10, 11], ProcedureId=[1, 1], ProcedureType=["OpenProcedure"] * 2,
          EstimatedValue=[120.0, 80.0])
    write(tmp_path, "lotcontracts", ProcedureId=[1], Value=[90.0])
    write(tmp_path, "terminations", ProcedureId=[2], TypeId=[1])
    write(tmp_path, "auctions", Id=[5], ProcedureId=[1])
    write(tmp_path, "auctionparticipations", Id=[1, 2], AuctionId=[5, 5], SupplierGroupId=[100, 101])
    write(tmp_path, "lotsubcriterions", ProcedureId=[1, 1])
    write(tmp_path, "suppliergroups", Id=[100, 101], ProcedureId=pd.array([None, None], dtype="Int64"),
          LotId=[10, 11])
    write(tmp_path, "suppliergroupsupplierlinks", SupplierGroupId=[100, 101], SupplierId=[1, 2])
    write(tmp_path, "suppliergroupunregisteredsupplierlinks", SupplierGroupId=[101], UnregisteredSupplierId=[1])

    model_table.build(tmp_path)
    v1 = pd.read_parquet(tmp_path / "procedure_model_features_v1.parquet").set_index("procedure_id")
    v2 = pd.read_parquet(tmp_path / "procedure_model_features_v2.parquet")
    first = v1.loc[1]
    assert first.total_award_value == 150 and first.total_estimated_value == 200
    assert first.max_received_offers == 4 and first.auction_participation_count == 2
    assert first.supplier_group_member_count == 3 and first.lot_contract_value == 90
    assert pd.isna(v1.loc[2].total_award_value) and v1.loc[2].total_award_value_missing == 1
    assert "procedure_id" not in v2 and "HasComplaint" not in v2 and len(v2) == 2


def test_stages_compile_and_select():
    for path in run.stage_files():
        ast.parse(path.read_text(encoding="utf-8"))
    names = [p.name.split("_")[0] for p in run.select("s71", None)]
    assert names == ["s00", "s01", "s71"]
