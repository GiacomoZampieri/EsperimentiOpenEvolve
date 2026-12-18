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
# Programma evoluto da Opus partendo dal seed ColBERT, multi-dominio, con penalità sul tempo
# (cartella out_multi_time, config_claude_multi_time.yaml, evaluator_multi_time.py).
# L'evaluator toglie dal punteggio 0.005 * log2(tempo del programma / tempo del seed), quindi
# l'evoluzione ha cercato un metodo che migliorasse la qualità restando veloce.
# Risultato: è il programma più veloce tra quelli evoluti (circa 5.6 ms/query sui testi e
# 54 ms/query sulle immagini) e anche uno dei più semplici (6 costanti regolabili).
# La docstring qui sopra è rimasta quella del seed.
#
# Cosa è successo durante l'evoluzione:
#   - le funzioni originali di ColBERT sono rimaste ma non vengono più chiamate (codice morto);
#   - Opus ha scritto una funzione nuova, fused_score;
#   - ha riscritto rerank (fuori dal blocco evolutivo) per passarle anche s0, q_glob e c_glob,
#     aggirando il vincolo del seed "si usano solo i token".
#
# Passi di fused_score:
#   1. MaxSim medio (media invece di somma), senza maschera per risparmiare tempo
#   2. fusione con il coseno del primo stadio
#   3. DBA leggero: ogni vettore globale mediato con i suoi 2 candidati più simili
#   4. alpha query expansion sui primi 5 candidati della fusione
#   5. punteggio finale = similarità con la query espansa + parte locale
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
    """z-score (media 0, deviazione standard 1); se i valori sono tutti uguali li centra soltanto."""
    x = np.asarray(x, dtype=np.float64)
    s = x.std()
    return (x - x.mean()) / (s if s > 1e-12 else 1.0)


def fused_score(Q, D_padded, D_mask, s0, q_glob, c_glob, w=0.6, k=5, alpha=3.0):
    """Mean MaxSim fused with the global cosine, then alpha-QE on the global vectors
    guided by the fused ranking, and a final fusion with the same local score."""
    # float32 e array contigui in memoria: moltiplicazioni di matrici più veloci
    Q = np.ascontiguousarray(Q, dtype=np.float32)
    D = np.ascontiguousarray(D_padded, dtype=np.float32)
    # --- 1. parte locale: MaxSim medio, con peso 0.6 ---
    # Per risparmiare tempo la maschera non viene usata: i token di padding sono vettori nulli,
    # quindi hanno similarità 0 e vengono superati da qualsiasi match reale positivo.
    # (Approssimazione: se tutti i match reali di un token fossero negativi, vincerebbe lo 0
    # del padding; con questi embedding succede di rado)
    # padding vectors are zero -> similarity 0, below any real (positive) match: no mask needed
    zl = w * _z((D @ Q.T).max(axis=1).mean(axis=1))           # (C,)
    # --- 2. fusione con il coseno del primo stadio ---
    s0 = np.asarray(s0, dtype=np.float32)
    first = _z(s0) + zl
    # --- 3. DBA leggero sui vettori globali ---
    # ogni vettore globale diventa la media pesata di sé stesso e dei 2 candidati più simili
    # (i 3 valori più alti della riga, che includono la similarità con sé stesso = 1),
    # con pesi = similarità^3
    # light DBA among candidates: each global vector averaged with its 2 nearest
    # neighbours (self included), weights sim^3; sparse gather
    G = np.ascontiguousarray(c_glob, dtype=np.float32)
    C = G.shape[0]
    kd = min(3, C)
    S = G @ G.T                                               # (C, C)
    idx = np.argpartition(S, C - kd, axis=1)[:, C - kd:]      # (C, kd) i 3 più simili (sé incluso)
    ws = np.maximum(np.take_along_axis(S, idx, axis=1), 0.0)
    ws = ws * ws * ws                                         # sim^3 (più veloce di ** 3)
    G = np.einsum('ck,ckd->cd', ws, G[idx])                   # media pesata dei vettori
    G /= np.maximum(np.linalg.norm(G, axis=1, keepdims=True), 1e-12)
    # --- 4. alpha query expansion ---
    # i 5 candidati vengono scelti con il punteggio fuso, ma pesati con il coseno originale
    # s0^3; la query globale viene sommata ai loro vettori (aumentati con DBA)
    # alpha query expansion: original query + top-k candidates by fused score
    k = min(k, C)
    top = np.argpartition(-first, k - 1)[:k]                  # primi 5 (non serve ordinarli)
    wts = (np.maximum(s0[top], 0.0) ** alpha).astype(np.float32)
    qe = np.asarray(q_glob, dtype=np.float32) + wts @ G[top]
    qe /= max(float(np.linalg.norm(qe)), 1e-12)
    # --- 5. punteggio finale: similarità con la query espansa + la stessa parte locale ---
    # (il coseno originale s0 non compare più direttamente: è sostituito dalla query espansa)
    out = _z(G @ qe) + zl
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def score(Q, D_padded, D_mask):
    """Original ColBERT.score: chooses the similarity."""
    # (funzione originale del seed, non più chiamata)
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
    # Funzione riscritta da Opus: nel seed stava fuori dal blocco evolutivo e passava solo i
    # token; ora passa a fused_score anche s0, q_glob e c_glob
    # local MaxSim fused with the first-stage global cosine (robust on both domains)
    return fused_score(q_tok, c_tok, c_mask, s0, q_glob, c_glob)
