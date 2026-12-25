"""Ispis ključnih brojeva za provjeru."""
def _au(g, a, m): return RES_SYN.get(f"{g} | {a} | {m}", {}).get("AUROC")
for g in GROUPS:
    print("\n", g)
    for a, m in [("C_kontekst", f"Autoencoder ({AE_SEEDS} seed)"), ("D_tekst", "Komponenta tekst [tabela+tekst+graf]"),
                 ("E_dobavljac", "Komponenta dobavljač (stratificirana)")]:
        if _au(g, a, m) is not None: print(f"  {a:12s} {m:45s} AUROC {_au(g, a, m):.3f}")
    ans = [v["AUROC"] for k, v in RES_SYN.items() if k.startswith(g + " | ") and k.endswith("Ansambl (AE + tekst + dobavljač): zbir")]
    print(f"  Ansambl (zbir), prosječni AUROC: {np.mean(ans):.3f}")
print("\nOznačeno po grupi:", SVE.grupa.value_counts().to_dict())
