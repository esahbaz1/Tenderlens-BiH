"""Arhitekture: autoencoder, FT-Transformer i TenderFuse (vlastiti multimodalni model)."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

TAU = 0.1  # temperatura kontrastivnog (InfoNCE) cilja

class AE(nn.Module):
    def __init__(s, d):
        super().__init__()
        s.e = nn.Sequential(nn.Linear(d, 64), nn.ReLU(), nn.Linear(64, 16))
        s.d = nn.Sequential(nn.Linear(16, 64), nn.ReLU(), nn.Linear(64, d))
    def forward(s, x): return s.d(s.e(x))

class FT(nn.Module):
    """FT-Transformer s maskiranjem feature-a (samonadzirano); opcionalno jedan token teksta."""
    def __init__(s, nf, d=64, L=3, h=4, tdim=0):
        super().__init__()
        s.w = nn.Parameter(torch.randn(nf, d) * 0.02); s.b = nn.Parameter(torch.zeros(nf, d))
        s.mt = nn.Parameter(torch.randn(nf, d) * 0.02)
        s.tp = nn.Linear(tdim, d) if tdim else None
        layer = nn.TransformerEncoderLayer(d, h, 2 * d, 0.1, batch_first=True, norm_first=True)
        s.enc = nn.TransformerEncoder(layer, L, enable_nested_tensor=False)
        s.ow = nn.Parameter(torch.randn(nf, d) * 0.02); s.ob = nn.Parameter(torch.zeros(nf))
    def forward(s, x, mask, t=None):
        tok = x.unsqueeze(-1) * s.w + s.b
        tok = torch.where(mask.unsqueeze(-1), s.mt.expand_as(tok), tok)
        if s.tp is not None: tok = torch.cat([s.tp(t).unsqueeze(1), tok], 1)
        h = s.enc(tok)
        if s.tp is not None: h = h[:, 1:]
        return (h * s.ow).sum(-1) + s.ob

class TenderFuse(nn.Module):
    DIMS = (32, 64, 67)                                  # tekst, naručilac, dobavljač (+3 statistike para)
    def __init__(s, nf, d=64, L=3, h=4):
        super().__init__()
        s.nf = nf
        s.w = nn.Parameter(torch.randn(nf, d) * 0.02); s.b = nn.Parameter(torch.zeros(nf, d))
        s.mt = nn.Parameter(torch.randn(nf, d) * 0.02)
        s.proj = nn.ModuleList([nn.Sequential(nn.Linear(k, d), nn.GELU(), nn.Linear(d, d)) for k in s.DIMS])
        s.modemb = nn.Parameter(torch.randn(3, d) * 0.02); s.modmask = nn.Parameter(torch.randn(3, d) * 0.02)
        layer = nn.TransformerEncoderLayer(d, h, 2 * d, 0.1, batch_first=True, norm_first=True)
        s.enc = nn.TransformerEncoder(layer, L, enable_nested_tensor=False)
        s.ow = nn.Parameter(torch.randn(nf, d) * 0.02); s.ob = nn.Parameter(torch.zeros(nf))
        s.heads = nn.ModuleList([nn.Linear(d, d) for _ in range(3)])
    def forward(s, x, fmask, mods, mmask):
        tok = x.unsqueeze(-1) * s.w + s.b
        tok = torch.where(fmask.unsqueeze(-1), s.mt.expand_as(tok), tok)
        P = [s.proj[i](mods[i]) for i in range(3)]
        mt = [(torch.where(mmask[:, i:i + 1], s.modmask[i].expand_as(P[i]), P[i]) + s.modemb[i]).unsqueeze(1)
              for i in range(3)]
        h = s.enc(torch.cat([tok] + mt, 1))
        rec = (h[:, :s.nf] * s.ow).sum(-1) + s.ob
        pred = [F.normalize(s.heads[i](h[:, s.nf + i]), dim=-1) for i in range(3)]
        tgt = [F.normalize(P[i], dim=-1) for i in range(3)]
        return rec, pred, tgt

def fuse_loss(model, x, mods, av, fm, mm):
    rec, pred, tgt = model(x, fm, mods, mm | ~av)         # nedostupni moduliteti su uvijek maskirani
    l_rec = F.smooth_l1_loss(rec[fm], x[fm])           # Huber: rijetke binarne zastave ne dominiraju gubitkom
    l_mod = x.new_zeros(())
    for i in (0, 2):                                      # ciljevi: tekst i dobavljač (naručilac je samo kontekst)
        sel = mm[:, i] & av[:, i]
        if int(sel.sum()) > 1:
            logits = pred[i][sel] @ tgt[i].T / TAU
            logits = logits.masked_fill(~av[:, i].unsqueeze(0), -1e4)
            l_mod = l_mod + F.cross_entropy(logits, sel.nonzero().squeeze(1))
    return l_rec + l_mod, float(l_rec), float(l_mod)
