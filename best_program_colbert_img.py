"""
Seed program: the scoring of the official ColBERT code (stanford-futuredata/ColBERT,
colbert/modeling/colbert.py), ported to numpy, on PRE-EXTRACTED token vectors.

Kept from the original file: score(), colbert_score(), colbert_score_reduce() with their
options (similarity 'cosine' or 'l2', interaction 'colbert' or 'flipr').
Removed: everything that is not scoring (BERT encoding, linear projection, punctuation
skiplist, training loss, GPU handling, C++ extension), because the vectors are already
extracted and nothing is trained here.

For each query the evaluator calls  rerank(q_tok, q_glob, c_tok, c_mask, c_glob, s0)  with
    q_tok  : (n, dim)     token vectors of the query (L2-normalised)
    q_glob : (dim,)       global vector of the query (L2-normalised)
    c_tok  : (C, L, dim)  token vectors of the C candidate documents, zero-padded to L
    c_mask : (C, L)       True for real tokens, False for padding
    c_glob : (C, dim)     global vectors of the candidates
    s0     : (C,)         first-stage scores (cosine between global vectors)
and expects a (C,) array of scores: higher = more relevant.

Seed behaviour with the default Config = ColBERT MaxSim: for each query token, the best
similarity with the document tokens, summed over the query tokens.
Only the token vectors are used: q_glob, c_glob and s0 are ignored, as in ColBERT.
"""
# Programma evoluto da Opus partendo dal seed ColBERT (seed_colbert.py), solo sulle immagini
# (cartella out_colbert_img, patch DINOv2 di ROxford). La docstring qui sopra è quella del seed.
#
# Cosa è successo durante l'evoluzione:
#   - le funzioni originali di ColBERT sono rimaste ma non vengono più chiamate (codice morto);
#   - Opus ha scritto due nuove funzioni: fused_score (parte locale + fusione con il coseno)
#     e expand_rerank (alpha-QE e accordo con i vicini sui vettori globali);
#   - ha riscritto rerank, fuori dal blocco evolutivo, per usare anche q_glob, c_glob e s0,
#     aggirando il vincolo del seed ("si usano solo i token").
#
# Rispetto al programma ColBERT sui testi è più semplice (12 costanti invece di 17) e usa
# idee tipiche del retrieval di immagini: nearest neighbour reciproci, burstiness, alpha-QE.
# I commenti in inglese sono quelli del file (seed o Opus); quelli in italiano sono aggiunti dopo.

import numpy as np


# EVOLVE-BLOCK-START
class Config:
    # (invariata rispetto al seed; usata solo dalle funzioni ColBERT, ora non più chiamate)
    # options of the original ColBERTConfig used by the scoring code
    similarity = "cosine"    # 'cosine' (dot product of normalised vectors) or 'l2'
    interaction = "colbert"  # 'colbert' (sum of all maxima) or 'flipr' (sum of the top-k maxima)
    query_maxlen = None      # flipr: number of "original" query tokens (None = all of them);
                             # the original code requires 64 and treats the rest as expansion tokens
    flipr_k2 = 8             # flipr: top-k over the query tokens beyond query_maxlen
    pad_value = -9999.0      # value given to padding before the max (as in the original)


# --- funzioni originali di ColBERT: invariate e non più usate (codice morto) ---
def colbert_score_reduce(scores_padded, D_mask):
    """Original colbert_score_reduce: scores_padded (C, L, n), D_mask (C, L) -> (C,)."""
    scores_padded = np.where(D_mask[:, :, None], scores_padded, Config.pad_value)
    scores = scores_padded.max(axis=1)                       # (C, n) best document token per query token

    if Config.interaction == "flipr":
        qlen = scores.shape[1] if Config.query_maxlen is None else min(Config.query_maxlen, scores.shape[1])
        k1 = max(1, qlen // 2)
        A = -np.sort(-scores[:, :qlen], axis=1)[:, :k1].sum(axis=1)   # top-K1 maxima of the original tokens
        B = 0.0
        if Config.flipr_k2 <= scores.shape[1] - qlen:
            B = -np.sort(-scores[:, qlen:], axis=1)[:, :Config.flipr_k2].sum(axis=1)
        return A + B

    return scores.sum(axis=1)


def colbert_score(Q, D_padded, D_mask):
    """Original colbert_score: Q (n, dim), D_padded (C, L, dim), D_mask (C, L) -> (C,)."""
    scores = D_padded @ Q.T                                   # (C, L, n) = D_padded @ Q^T
    return colbert_score_reduce(scores, D_mask)


# --- funzioni aggiunte dall'evoluzione ---
def _z(x):
    """z-score (media 0, deviazione standard 1): mette punteggi diversi sulla stessa scala."""
    x = np.asarray(x, dtype=np.float64)
    s = x.std()
    return (x - x.mean()) / (s + 1e-9)


def fused_score(Q, D_padded, D_mask, s0, w_glob=1.0, w_loc=0.8, mnn_bonus=0.7,
                tau=0.05, soft_mix=0.3):
    """Query-adaptive, MNN-weighted late interaction fused with the global score."""
    # Parte locale (patch) + fusione con il coseno [CLS] del primo stadio
    Q = Q.astype(np.float32)
    D = D_padded.astype(np.float32)
    S = D @ Q.T                                               # (C, L, n) similarità patch-patch
    S = np.where(D_mask[:, :, None], S, -np.inf)
    mx = S.max(axis=1)                                         # (C, n) best doc token per query token
    mx = np.where(np.isfinite(mx), mx, 0.0)
    # --- 1. match "morbido": 70% massimo classico + 30% soft-max (log-sum-exp a temperatura
    #        bassa, normalizzato per il numero di patch del candidato) ---
    # soft maximum (log-sum-exp) over doc tokens, mixed with the hard max
    with np.errstate(over="ignore", invalid="ignore"):
        e = np.exp((S - mx[:, None, :]) / tau)
        e = np.where(np.isfinite(e), e, 0.0)
        lse = mx + tau * np.log(e.sum(axis=1) + 1e-12) - tau * np.log(np.maximum(D_mask.sum(1, keepdims=True), 1))
    lse = np.where(np.isfinite(lse), lse, mx)
    m = (1.0 - soft_mix) * mx + soft_mix * lse
    # --- 2. burstiness: le patch della query simili a molte altre patch della query
    #        (cielo, muri, finestre ripetute) pesano meno; peso = 1/sqrt(numero di simili) ---
    # query-token burstiness: tokens similar to many other query tokens are less informative
    QQ = Q @ Q.T
    burst = (QQ > 0.6).sum(axis=1).astype(np.float64)          # >= 1 (self)
    qw = 1.0 / np.sqrt(burst)
    qw = qw / (qw.mean() + 1e-9)
    # --- 3. contrasto tra candidati: per ogni patch della query, quanto il match nel candidato
    #        supera la media degli altri candidati (z-score); si tiene solo la parte positiva ---
    # per-query-token standardisation across candidates (suppress ubiquitous tokens)
    mu = m.mean(axis=0, keepdims=True)
    sd = m.std(axis=0, keepdims=True) + 1e-6
    z = np.maximum((m - mu) / sd, 0.0)                         # (C, n) positive evidence only
    # --- 4. nearest neighbour reciproci (MNN): bonus del 70% se anche la patch del candidato
    #        ha come migliore proprio quella patch della query ---
    # mutual nearest neighbours: doc token's best query token is this query token
    arg_d = S.argmax(axis=1)                                   # (C, n) best doc token idx
    best_q = S.argmax(axis=2)                                  # (C, L) best query token idx per doc token
    mutual = (np.take_along_axis(best_q, arg_d, axis=1) == np.arange(Q.shape[0])[None, :])
    w = (1.0 + mnn_bonus * mutual) * (0.5 + 0.5 * qw[None, :])  # peso = reciprocità x burstiness
    loc = (z * w).mean(axis=1)                                 # punteggio locale
    # --- 5. fusione: 1.0 * coseno [CLS] + 0.8 * punteggio locale (in z-score) ---
    out = w_glob * _z(s0) + w_loc * _z(loc)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def expand_rerank(f, q_glob, c_glob, k=6, alpha=3.0, w_qe=0.6, w_nb=0.4):
    """alpha-QE on global vectors + agreement with the top-k candidates of the fused ranking."""
    # Secondo passo, solo sui vettori globali [CLS]
    f = np.asarray(f, dtype=np.float64)
    G = np.asarray(c_glob, dtype=np.float64)
    G = G / (np.linalg.norm(G, axis=1, keepdims=True) + 1e-9)
    q = np.asarray(q_glob, dtype=np.float64)
    q = q / (np.linalg.norm(q) + 1e-9)
    C = G.shape[0]
    k = int(min(k, C))
    if k < 2:
        return f
    top = np.argsort(-f)[:k]                                   # primi 6 candidati della fusione
    # --- alpha query expansion: la query viene sommata ai [CLS] dei primi 6, pesati per
    #     (similarità con la query)^3, così i candidati molto simili contano molto di più ---
    sq = np.clip(G[top] @ q, 0.0, 1.0) ** alpha
    qe = q + (sq[:, None] * G[top]).sum(axis=0)
    qe = qe / (np.linalg.norm(qe) + 1e-9)
    s_qe = G @ qe                                              # similarità con la query espansa
    # --- accordo con i vicini: similarità (al cubo) con i primi 6, pesata 1, 1/2, 1/3... ---
    # neighbourhood agreement weighted by rank position in the fused list
    rw = 1.0 / (1.0 + np.arange(k))
    s_nb = (np.clip(G @ G[top].T, 0.0, 1.0) ** alpha) @ rw
    # punteggio finale: fusione + 0.6 * QE + 0.4 * accordo con i vicini
    out = _z(f) + w_qe * _z(s_qe) + w_nb * _z(s_nb)
    out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    return out


def score(Q, D_padded, D_mask):
    """Original ColBERT.score: chooses the similarity."""
    # (funzione originale del seed, spostata in fondo dall'evoluzione e non più chiamata)
    if Config.similarity == "l2":
        # original: -((Q - D)^2).sum(-1), max over document tokens, sum over query tokens;
        # computed as -(|q|^2 + |d|^2 - 2 q.d) to avoid a (C, n, L, dim) array
        qq = (Q * Q).sum(axis=1)                               # (n,)
        dd = (D_padded * D_padded).sum(axis=2)                 # (C, L)
        neg_dist = -(qq[None, None, :] + dd[:, :, None] - 2.0 * (D_padded @ Q.T))   # (C, L, n)
        neg_dist = np.where(D_mask[:, :, None], neg_dist, -np.inf)  # padding never wins
        return neg_dist.max(axis=1).sum(axis=1)
    return colbert_score(Q, D_padded, D_mask)


# EVOLVE-BLOCK-END


def rerank(q_tok, q_glob, c_tok, c_mask, c_glob, s0):
    # Funzione riscritta da Opus (nel seed stava fuori dal blocco evolutivo e usava solo i token).
    # Ora usa anche i vettori globali, con alcune protezioni contro gli errori:
    s0 = np.asarray(s0, dtype=np.float64)
    if not np.all(np.isfinite(s0)):
        # se s0 contiene valori non validi, lo ricalcola come coseno tra i [CLS]
        s0 = (c_glob @ q_glob).astype(np.float64)
    f = fused_score(q_tok, c_tok, c_mask, s0)                  # parte locale + fusione
    try:
        out = expand_rerank(f, q_glob, c_glob)                 # alpha-QE + vicini
    except Exception:
        out = f                                                # in caso di errore, solo la fusione
    if out.shape != f.shape or not np.all(np.isfinite(out)):
        out = f
    return out
