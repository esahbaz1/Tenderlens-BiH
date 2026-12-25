"""BERTić embeddinzi naziva postupaka."""
EMB_PATH, IDX_PATH = OUT_DIR / "name_emb_bertic_v1.npy", OUT_DIR / "name_idx_v1.parquet"

_low = dict(zip("абвгдђежзијклљмнњопрстћуфхцчџш",
                ["a","b","v","g","d","đ","e","ž","z","i","j","k","l","lj","m","n","nj","o","p","r","s",
                 "t","ć","u","f","h","c","č","dž","š"]))
_map = {**_low, **{k.upper(): v.capitalize() for k, v in _low.items()}}
_tab = str.maketrans(_map)
def cyr2lat(s): return s.translate(_tab)

if EMB_PATH.exists() and IDX_PATH.exists():
    print("Embeddinzi već postoje, preskačem:", EMB_PATH)
else:
    assert DEV == "cuda", "Računanje embeddinga traži GPU"
    from transformers import AutoTokenizer, AutoModel
    P = pd.read_parquet(DATA_DIR / "procedures_clean.parquet", columns=["Id", "Name"])
    P["Name"] = P["Name"].fillna("").astype(str).map(cyr2lat)
    codes, uniq = pd.factorize(P["Name"])
    print("redova:", len(P), "| jedinstvenih naziva:", len(uniq))
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    mdl = AutoModel.from_pretrained(MODEL_NAME).cuda().half().eval()
    order = np.argsort([len(u) for u in uniq])          # sortirano po dužini radi brzine
    emb = np.zeros((len(uniq), mdl.config.hidden_size), dtype=np.float16)
    t0 = time.time()
    with torch.no_grad():
        for i in range(0, len(order), EMB_BATCH):
            idx = order[i:i + EMB_BATCH]
            b = tok([uniq[j] for j in idx], truncation=True, max_length=MAX_LEN,
                    padding=True, return_tensors="pt").to("cuda")
            h = mdl(**b).last_hidden_state
            m_ = b["attention_mask"].unsqueeze(-1).half()
            emb[idx] = ((h * m_).sum(1) / m_.sum(1).clamp(min=1)).float().cpu().numpy().astype("float16")
            if (i // EMB_BATCH) % 100 == 0:
                print(f"{i}/{len(order)}  {time.time() - t0:.0f}s", flush=True)
    assert np.isfinite(emb).all()
    np.save(EMB_PATH, emb)
    pd.DataFrame({"procedure_id": P["Id"].values, "name_idx": codes}).to_parquet(IDX_PATH, index=False)
    persist(EMB_PATH); persist(IDX_PATH)
    del mdl; torch.cuda.empty_cache()
    print("Gotovo:", emb.shape, f"{time.time() - t0:.0f}s")
