"""FT-Transformer nad tabelarnim podacima."""
from sklearn.decomposition import PCA
assert DEV == "cuda", "Faza s12 traži GPU"
assert SYN, "Prvo pokreni fazu s10"

emb = np.load(OUT_DIR / "name_emb_bertic_v1.npy")
NI = pd.read_parquet(OUT_DIR / "name_idx_v1.parquet")
samp = np.random.default_rng(SEED).choice(len(emb), 100_000, replace=False)
pca = PCA(32, random_state=0).fit(emb[samp].astype("float32"))
Z = np.vstack([pca.transform(emb[i:i + 100_000].astype("float32"))
               for i in range(0, len(emb), 100_000)]).astype("float32")
Z /= Z[samp].std()
del emb
print("PCA objašnjena varijansa:", round(pca.explained_variance_ratio_.sum(), 3))
name_map = NI.set_index("procedure_id")["name_idx"]
df["name_idx"] = df.procedure_id.map(name_map)
name_idx_of = lambda ids: name_map.reindex(ids).values.astype(int)

for gname in GROUPS:
    D_ = SYN[gname]; print(f"\n=== {gname}")
    Ttr, Tall = Z[name_idx_of(D_["ids_tr"])], Z[name_idx_of(D_["ids_all"])]
    eval_scores(gname, "FT-Transformer", ft_score(ft_train(D_["Xtr"]), D_["Xall"]))
    eval_scores(gname, "FT-Transformer+tekst", ft_score(ft_train(D_["Xtr"], Ttr), D_["Xall"], Tall))

print("\n", pd.DataFrame(RES_SYN).T.to_string())
save_json(RES_SYN, "sint_results_v2.json")
