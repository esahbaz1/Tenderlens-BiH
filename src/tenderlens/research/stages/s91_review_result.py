"""Rezultat ručnog pregleda."""
def _rezultat_pregleda():
    from scipy.stats import fisher_exact
    from sklearn.metrics import cohen_kappa_score
    def ucitaj(ime):
        for d in (DRIVE_OUT, OUT_DIR):
            if (d / ime).exists():
                R = pd.read_csv(d / ime, sep=None, engine="python", encoding="utf-8-sig")
                R["ocjena_0_2"] = pd.to_numeric(R["ocjena_0_2"], errors="coerce")
                return R.dropna(subset=["ocjena_0_2"])[["rb", "ocjena_0_2"]]
        return None
    R1, R2 = ucitaj("pregled_ocijenjen.csv"), ucitaj("pregled_ocijenjen_2.csv")
    if R1 is None or len(R1) == 0:
        print("RUČNI PREGLED JOŠ NIJE URAĐEN: nema ocijenjenog fajla pregled_ocijenjen.csv."); return None
    kljuc = None
    for d in (DRIVE_OUT, OUT_DIR):
        if (d / "pregled_kljuc.csv").exists():
            kljuc = pd.read_csv(d / "pregled_kljuc.csv", encoding="utf-8-sig"); break
    assert kljuc is not None, "Nema pregled_kljuc.csv"
    R = R1.merge(kljuc, on="rb")
    R["vrijedi"] = R.ocjena_0_2 == 2
    R["neobicno"] = R.ocjena_0_2 >= 1
    print(f"Ocijenjeno {len(R)} od {len(kljuc)} redova")
    izlaz = {"ocijenjeno": len(R), "ukupno": len(kljuc)}
    for col, naziv in (("vrijedi", "ocjena 2"), ("neobicno", "ocjena 1 ili 2")):
        t = R.groupby("oznacen")[col].agg(["sum", "count", "mean"])
        print(f"\n{naziv} (oznacen: 0 = slučajni, 1 = model označio)\n", t.to_string())
        ct = pd.crosstab(R.oznacen, R[col])
        p = float(fisher_exact(ct.values)[1]) if ct.shape == (2, 2) else None
        print("Fisher p =", "nije moguće izračunati" if p is None else round(p, 4))
        izlaz[naziv] = {"oznaceni": float(t["mean"].get(1, np.nan)), "slucajni": float(t["mean"].get(0, np.nan)), "p": p}
    print("\nPo izvoru (ocjena 2):\n", R[R.oznacen == 1].groupby("izvor").vrijedi.agg(["sum", "count", "mean"]).to_string())
    if R2 is not None and len(R2):
        z = R1.merge(R2, on="rb", suffixes=("_1", "_2"))
        izlaz["kappa"] = float(cohen_kappa_score(z.ocjena_0_2_1.astype(int), z.ocjena_0_2_2.astype(int), weights="linear"))
        print(f"\nSlaganje dva ocjenjivača (ponderisana kappa, {len(z)} redova): {izlaz['kappa']:.2f}")
    save_json(izlaz, "rucni_pregled_v1.json")
    return izlaz
RUCNI = _rezultat_pregleda()
