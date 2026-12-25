"""Izrada izvještaja o podacima.

Izvezeno iz Colab notebooka bez izmjena logike (putanje /content). Zapis analize izvršene u Colabu; kao samostalna skripta nije testiran.
"""

# %%
from pathlib import Path
import pandas as pd
import duckdb
from datetime import datetime

DATA_DIR = Path("/content/tenderlens_clean_v1")
OUTPUT_FILE = DATA_DIR / "tenderlens_bih_analysis_handoff.md"

sections = []

def add_heading(text, level=2):
    sections.append("\n" + "#" * level + " " + text + "\n")

def add_text(text):
    sections.append(text + "\n")

def add_df(title, df, max_rows=None):
    add_heading(title, 3)

    if df is None or df.empty:
        add_text("_Nema dostupnih podataka._")
        return

    view = df.copy()

    if max_rows is not None and len(view) > max_rows:
        view = view.head(max_rows)

    sections.append(view.to_markdown(index=False) + "\n")

def read_csv_if_exists(name):
    path = DATA_DIR / name
    if path.exists():
        return pd.read_csv(path)
    return None

def read_parquet_if_exists(name):
    path = DATA_DIR / name
    if path.exists():
        return pd.read_parquet(path)
    return None

add_heading("TENDERLENS BiH – ANALIZA PODATAKA I PLAN MODELA", 1)

add_text(
    f"Datum generisanja izvještaja: {datetime.now().strftime('%d.%m.%Y. %H:%M')}\n\n"
    "Ovaj dokument predstavlja pregled dosadašnje analize podataka, "
    "čišćenja, provjera kvaliteta i pripreme karakteristika za projekat "
    "TenderLens BiH."
)

add_heading("Cilj projekta")

add_text("""
TenderLens BiH je projekat za otkrivanje potencijalnih anomalija u javnim
nabavkama u Bosni i Hercegovini.

Planirani pristup uključuje analizu kombinacije:
- tekstualnih podataka o postupcima i ugovorima;
- numeričkih podataka, poput vrijednosti ugovora i broja ponuda;
- podataka o naručiocima i ponuđačima;
- veza između postupaka, lotova, ugovora i grupa ponuđača;
- podataka o aukcijama i raskidima ugovora.

Cilj nije automatski proglasiti postupak nepravilnim, nego izdvojiti
neuobičajene obrasce koji zaslužuju dodatnu provjeru i omogućiti
objašnjenje zbog čega je određeni postupak označen.
""")

add_heading("Izvor podataka")

add_text("""
- Izvor: Open e-Nabavke BiH API (https://open.ejn.gov.ba)
- Hugging Face repozitorij: IPMIS/tenderlens_bih
- Dataset je privatan.
- Korištene su 34 odabrane kanonske tabele.
- Starije, testne i recovery verzije nisu miješane s kanonskim tabelama.
- Originalni podaci na Hugging Faceu nisu mijenjani.
""")

add_heading("Dosadašnje čišćenje podataka")

add_text("""
Za 34 odabrane tabele napravljene su lokalne Parquet verzije.

Dosadašnje čišćenje:
- tekstualne vrijednosti su očišćene pomoću TRIM;
- prazni tekstualni stringovi pretvoreni su u NULL;
- ostali tipovi podataka zadržani su bez automatskog mijenjanja;
- podaci su sačuvani u Parquet formatu uz ZSTD kompresiju.

Nisu rađene sljedeće operacije:
- brisanje dupliranih zapisa;
- automatsko ispravljanje sumnjivih vrijednosti;
- brisanje zapisa s nedostajućim referencama;
- uklanjanje ekstremnih vrijednosti iz izvornih tabela.

Nedostajuće vrijednosti i sumnjivi zapisi ostaju sačuvani.
""")

add_heading("Pregled svih 34 tabela")

quality_df = read_parquet_if_exists("data_quality_report.parquet")

if quality_df is None:
    quality_df = read_csv_if_exists("data_quality_report.csv")

add_df("Broj zapisa, kolona i nedostajućih vrijednosti", quality_df)

if quality_df is not None:
    add_text(
        f"Ukupan broj tabela: {len(quality_df):,}\n\n"
        f"Ukupan broj zapisa: {quality_df['total_rows'].sum():,}\n\n"
        f"Ukupan broj kolona kroz sve tabele: "
        f"{quality_df['total_columns'].sum():,}\n\n"
        f"Ukupan broj nedostajućih vrijednosti: "
        f"{quality_df['missing_cells'].sum():,}\n\n"
        f"Ukupan broj duplikata ID-jeva prema provedenoj provjeri: "
        f"{quality_df['duplicate_ids'].fillna(0).sum():,.0f}"
    )

add_heading("Detaljna analiza nedostajućih vrijednosti")

column_quality = read_csv_if_exists("column_quality_report.csv")

if column_quality is not None:
    for table in column_quality["table_name"].unique():
        table_df = column_quality[
            column_quality["table_name"] == table
        ].sort_values("missing_percent", ascending=False)

        add_df(
            f"Nedostajuće vrijednosti – {table}",
            table_df
        )

add_heading("Provjera povezanosti tabela – strani ključevi")

add_text("""
U ranijoj provjeri 29 odnosa između tabela utvrđeno je da je 21 odnos
potpuno povezan.

Zabilježeni su sljedeći nepovezani zapisi:

- LotSubcriterions.LotId -> Lots.Id: 10
- SupplierGroups.LotId -> Lots.Id: 6.460
- SupplierGroups.ProcedureId -> Procedures.Id: 63
- SupplierGroups.ExemptionId -> Exemptions.Id: 167
- SupplierGroupSupplierLinks.SupplierGroupId -> SupplierGroups.Id: 1
- SupplierGroupSupplierLinks.SupplierId -> Suppliers.Id: 6
- SupplierGroupUnregisteredSupplierLinks.UnregisteredSupplierId
  -> UnregisteredSuppliers.Id: 13
- SupplierActivityTypeLinks.SupplierId -> Suppliers.Id: 8

Ovi zapisi nisu brisani. Nedostajuće reference treba uzeti u obzir
prilikom daljnjeg povezivanja podataka.
""")

add_heading("Detaljna analiza Awards tabele")

add_text("""
Ukupan broj Awards zapisa: 1.827.515.

Identifikovani su sljedeći sumnjivi obrasci:
- 1 ekstremno visoka vrijednost ugovora;
- 7 ekstremno velikih brojeva primljenih ponuda;
- 0 slučajeva gdje je broj prihvatljivih ponuda veći od broja primljenih;
- 20 slučajeva gdje je vrijednost ugovora jednaka broju primljenih ponuda;
- ukupno 26 zapisa izdvojenih za pregled.

Oznake predstavljaju upozorenja, a ne potvrđene nepravilnosti.
Izvorni Awards zapisi nisu mijenjani.
""")

award_flags = read_parquet_if_exists("award_quality_flags.parquet")

if award_flags is not None:
    add_df(
        "Zapisi iz Award kontrole kvaliteta",
        award_flags,
        max_rows=100
    )

add_text("""
Posebno sumnjiv zapis:

- Awards.Id: 1587714
- ProcedureId: 1350697
- ProcedureNumber: 215-8-1-126/17
- ProcedureType: DirectAgreement
- Value: 4.402.376.070.005
- NumberOfReceivedOffers: 0
- NumberOfAcceptableOffers: 0
- IsContractConcluded: False

Vrijednost je ekstremna i zahtijeva provjeru. Sličnost njenog reda
veličine s poreskim brojem naručioca može ukazivati na grešku unosa,
ali to nije dokaz i vrijednost nije automatski ispravljena.

Primjeri ekstremnih brojeva ponuda:
- 31.480
- 13.946
- 10.235
- 3.500
- 3.300
- 1.111
- 211

Postoje i slučajevi u kojima se vrijednost ugovora poklapa s brojem
ponuda. Takva poklapanja ne predstavljaju sama po sebi grešku.
""")

add_heading("Kreiranje procedure_features_v2")

add_text("""
Napravljen je skup procedure_features_v2.parquet.

Rezultat:
- 1.759.231 red;
- 1.759.231 jedinstvenih postupaka;
- jedan red predstavlja jedan postupak;
- ukupno 78 kolona.

Podaci su agregirani na nivou ProcedureId, prije povezivanja s
osnovnom tabelom Procedures.

Uključene su agregacije iz:
- Awards;
- Lots;
- LotContracts;
- Terminations;
- Auctions i AuctionParticipations;
- LotSubcriterions;
- SupplierGroups i povezanih tabela ponuđača.

Kod povezivanja tabela izbjegnuto je direktno spajanje više
neagregiranih one-to-many tabela koje bi umnožilo broj redova.

Nedostajuće finansijske vrijednosti ostale su NULL.
Brojačke karakteristike bez povezanih događaja popunjene su nulom.

SupplierGroups su povezani s postupcima preko ProcedureId ili
preko LotId kada direktna veza nije dostupna.
""")

add_heading("Osnovne statistike i raspodjele")

add_text("""
Status postupaka:
- Completed: 1.699.463 (96,60%)
- PostAnnounced: 39.298 (2,23%)
- Announced: 20.470 (1,16%)

Vrste postupaka:
- DirectAgreement: 1.444.749
- OpenProcedure: 148.581
- CompetitiveRequest: 146.889
- NegotiatedProcedureWithoutProcurementNotice: 16.750
- NegotiatedProcedureWithProcurementNotice: 1.016
- RestrictedProcedure: 904
- ConceptualDesign: 337
- CompetitiveDialog: 5

Broj ponuda po statusu:
- Completed: 1.391.030 nula, 240.618 pozitivnih,
  67.815 nedostajućih.
- PostAnnounced: 21.517 nula, 6.048 pozitivnih,
  11.733 nedostajućih.
- Announced: 0 nula, 767 pozitivnih, 19.703 nedostajućih.

Nula ponuda nije automatski greška i ne treba je tretirati kao
nedostajuću vrijednost.
""")

add_heading("Trenutni skup karakteristika za model")

feature_file = DATA_DIR / "procedure_model_features_v2.parquet"

if feature_file.exists():
    feature_schema = con.execute(
        f"DESCRIBE SELECT * FROM read_parquet('{feature_file.as_posix()}')"
    ).fetchdf()

    feature_names = feature_schema["column_name"].tolist()

    add_text(
        f"Datoteka: {feature_file.name}\n\n"
        f"Broj redova: 1.759.231\n\n"
        f"Broj kolona: {len(feature_names)}"
    )

    feature_schema.columns = ["column_name", "data_type", "extra", "key", "default", "extra_info"]
    add_df("Struktura trenutnog skupa karakteristika", feature_schema)

else:
    add_text("Datoteka procedure_model_features_v2.parquet nije pronađena.")

numeric_report = read_csv_if_exists("numeric_features_report.csv")
add_df("Statistike numeričkih karakteristika – prethodna verzija", numeric_report)

categorical_report = read_csv_if_exists("categorical_features_report.csv")
add_df("Statistike kategorijskih karakteristika – prethodna verzija", categorical_report)

add_text("""
Važni rezultati prethodne analize:

- total_award_value: maksimum 4.402.376.070.005;
- avg_received_offers: maksimum 15.740,5;
- max_received_offers: maksimum 31.480;
- total_estimated_value: 81,82% nedostajućih vrijednosti;
- lot_contract_value: 97,37% nedostajućih vrijednosti;
- total_award_value: 5,64% nedostajućih vrijednosti.

Finansijske karakteristike imaju i log1p transformacije i oznake
nedostajućih vrijednosti.

Kategorijske karakteristike:
Type, Status, AwardType, ContractType, ContractCategoryId.

Logičke karakteristike:
HasLots, IsAuctionOnline, IsJointProcurement, IsMasterAgreement,
IsOnBehalfProcurement, IsElectronicOffer, HasComplaint.

IsElectronicOffer i HasComplaint imaju samo jednu vrijednost False
i zato su izostavljene iz trenutnog skupa za model.
procedure_id je sačuvan u ranijem skupu, ali nije ulazna karakteristika.
""")

add_heading("Dosadašnje metodološke odluke")

add_text("""
1. Ne brisati izvorne zapise zbog nedostajućih podataka.
2. Ne mijenjati sumnjive finansijske vrijednosti bez dokaza.
3. Ne tretirati sve nule kao nedostajuće vrijednosti.
4. Ne koristiti nazive i identifikatore kao direktne numeričke ulaze.
5. Koristiti ID-jeve za povezivanje tabela i graf analizu.
6. Agregirati one-to-many tabele prije povezivanja na nivo postupka.
7. Sačuvati originalne vrijednosti i odvojeno dodavati transformacije.
8. Ekstremne vrijednosti označiti za pregled, ne automatski ukloniti.
9. Ne smatrati statističku anomaliju dokazom korupcije ili nepravilnosti.
""")

add_heading("Otvorena pitanja za daljnji rad")

add_text("""
- Da li je Isolation Forest najbolji početni algoritam?
- Da li treba koristiti LOF, Local Outlier Factor, ili druge metode?
- Da li je bolje koristiti više modela i kombinovati njihove rezultate?
- Kako tretirati veoma rijetke finansijske karakteristike?
- Da li koristiti sve postupke ili napraviti odvojene modele po vrstama
  postupaka?
- Kako pravilno obraditi kategorijske karakteristike?
- Da li koristiti RobustScaler, log transformacije ili druge metode?
- Kako izbjeći da model označi legitimne velike nabavke kao anomalije?
- Kako uključiti tekstualne podatke i graf odnose ponuđača?
- Kako napraviti objašnjenja za svaki označeni postupak?
- Kako evaluirati model bez pouzdanih unaprijed označenih anomalija?
- Kako razdvojiti kvalitet podataka od stvarnih indikatora rizika?
""")

add_heading("Pitanja za nezavisnu preporuku drugog AI modela")

add_text("""
Na osnovu kompletne dokumentacije, predloži najbolji naučno i tehnički
opravdan nastavak projekta TenderLens BiH.

Molim te da:

1. Kritički procijeniš dosadašnje čišćenje i feature engineering.
2. Identifikuješ moguće greške u metodologiji ili nedostatke.
3. Predložiš koje karakteristike treba koristiti, transformisati ili
   izostaviti i obrazložiš svaku odluku.
4. Predložiš način obrade nedostajućih i ekstremnih vrijednosti.
5. Uporediš prikladne metode za unsupervised anomaly detection.
6. Predložiš konkretan plan treniranja i evaluacije za 1,75 miliona
   postupaka.
7. Objasniš kako uključiti graf odnose ponuđača, naručilaca i postupaka.
8. Predložiš kako dodati tekstualnu analizu naziva i opisa nabavki.
9. Predložiš način objašnjavanja rezultata modela.
10. Razdvojiš ono što je potrebno uraditi odmah od naprednijih
    mogućnosti za kasnije.

Nemoj automatski pretpostaviti da je Isolation Forest najbolji izbor.
Želim nezavisnu procjenu i obrazloženje odluka. Također, nemoj
preporučivati brisanje podataka bez jasnog opravdanja.

Predloži fazni plan rada koji je realno moguće implementirati u
Google Colab okruženju.
""")

document = "\n".join(sections)

OUTPUT_FILE.write_text(
    document,
    encoding="utf-8"
)

print("=" * 80)
print("TENDERLENS BiH – DOKUMENTACIJA JE NAPRAVLJENA")
print("=" * 80)

print("Lokacija:", OUTPUT_FILE)
print("Veličina:", round(OUTPUT_FILE.stat().st_size / 1024, 2), "KB")
print("Broj znakova:", len(document))
print("\nDokument sadrži:")
print("- opis projekta i izvora podataka")
print("- izvještaj za svih 34 tabela")
print("- analizu nedostajućih vrijednosti")
print("- provjere povezanosti tabela")
print("- kontrolu kvaliteta Awards podataka")
print("- feature engineering")
print("- trenutne karakteristike za model")
print("- metodološke odluke i otvorena pitanja")
print("- pitanja za drugi AI")
