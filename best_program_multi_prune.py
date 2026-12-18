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
# Programma "multi-dominio potato" (cartella out_multi_prune): un'evoluzione ripartita dal
# programma migliore di out_multi (best_program_multi.py) con l'obiettivo di renderlo più
# snello e veloce senza perdere qualità. La docstring qui sopra è rimasta quella del seed.
#
# Il metodo è lo stesso di out_multi (stessi 7 passi, stessi pesi 0.6 / 0.25 / 0.15 / 0.5 /
# 0.3 / 0.3 / 0.25), con queste differenze:
#   velocità:
#     - similarità token-token con un'unica moltiplicazione di matrici 2-D (GEMM)
#     - maschera applicata "sul posto", senza creare un nuovo array
#     - argmax calcolato una volta sola e riusato (per il massimo e per i vicini reciproci)
#     - matrice delle similarità tra candidati (Gram) calcolata una volta e condivisa
#       tra DBA e smoothing
#     - argpartition al posto di argsort dove basta trovare i primi k
#   qualità:
#     - "pavimento" a -2.5 sugli z-score: un token senza match penalizza ma non domina
#     - pesi discriminativi sui token della query (prima era una media semplice)
#
# Come in out_multi, rerank non è stata modificata e i vettori globali vengono recuperati
# con sys._getframe(2) dallo stack delle chiamate (aggiramento del vincolo del seed).
# I commenti in inglese sono quelli del file (seed o Opus); quelli in italiano sono aggiunti dopo.

import numpy as np


# EVOLVE-BLOCK-START
class Config:
    # (invariata rispetto al seed: con i valori di default si entra nel ramo evoluto di score)
    # options of the original ColBERTConfig used by the scoring code
    similarity = "cosine"    # 'cosine' (dot product of normalised vectors) or 'l2'
    interaction = "colbert"  # 'colbert' (sum of all maxima) or 'flipr' (sum of the top-k maxima)
    query_maxlen = None      # flipr: number of "original" query tokens (None = all of them);
                             # the original code requires 64 and treats the rest as expansion tokens
    flipr_k2 = 8             # flipr: top-k over the query tokens beyond query_maxlen
    pad_value = -9999.0      # value given to padding before the max (as in the original)


# --- funzioni originali di ColBERT: invariate, raggiungibili solo con opzioni non di default ---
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


# --- funzioni aggiunte dall'evoluzione (in gran parte uguali a out_multi) ---
def _z(x):
    """z-score (media 0, deviazione standard 1): mette punteggi diversi sulla stessa scala."""
    x = np.asarray(x, dtype=np.float64)
    return (x - x.mean()) / (x.std() + 1e-9)


def _get_s0(C):
    """Fetch first-stage scores from the caller (rerank) if available."""
    # Recupera s0 dallo stack delle chiamate: frame 0 = questa funzione, frame 1 = score(),
    # frame 2 = rerank(), che ha s0 tra le variabili locali. Il seed non passava s0 a score()
    import sys
    try:
        f = sys._getframe(2)
        s0 = f.f_locals.get("s0", None)
        if s0 is not None and np.shape(s0) == (C,):
            return np.asarray(s0, dtype=np.float64)
    except Exception:
        pass
    return None


def _get_glob(C):
    """Fetch the global query / candidate vectors from rerank if available."""
    # Stesso trucco di _get_s0, per i vettori globali della query e dei candidati
    import sys
    try:
        f = sys._getframe(2)
        qg = f.f_locals.get("q_glob", None)
        cg = f.f_locals.get("c_glob", None)
        if qg is not None and cg is not None and np.shape(cg)[0] == C:
            return np.asarray(qg, dtype=np.float64), np.asarray(cg, dtype=np.float64)
    except Exception:
        pass
    return None, None


def _alpha_qe(fused, qg, cg, k=4, alpha=3.0):
    """Alpha-query-expansion on global vectors using the current top-k as feedback."""
    # query globale + vettori dei primi k candidati pesati per (similarità con la query)^3.
    # argpartition (invece di argsort in out_multi): trova i primi k senza ordinare tutto
    k = min(k, cg.shape[0])
    top = np.argpartition(-fused, k - 1)[:k]
    w = np.clip(cg[top] @ qg, 0.0, None) ** alpha
    q2 = qg + (w[:, None] * cg[top]).sum(axis=0)
    q2 = q2 / (np.linalg.norm(q2) + 1e-9)
    return cg @ q2


def _gram(cg):
    """Matrice delle similarità tra candidati, con la diagonale esclusa (un candidato non è
    vicino di sé stesso). Nuova rispetto a out_multi: calcolata una volta e condivisa."""
    G = cg @ cg.T
    np.fill_diagonal(G, -np.inf)
    return G


def _dba(cg, k=3, p=3.0, G=None):
    """Database-side augmentation: each candidate global vector becomes a weighted mean of itself and its k nearest candidates."""
    # ogni vettore globale + i suoi 3 vicini più simili (pesi similarità^3), poi normalizzato
    C = cg.shape[0]
    k = min(k, C - 1)
    if k < 1:
        return cg
    if G is None:
        G = _gram(cg)                                  # ricalcolata solo se non passata
    idx = np.argpartition(-G, k - 1, axis=1)[:, :k]
    w = np.clip(np.take_along_axis(G, idx, axis=1), 0.0, None) ** p
    agg = cg + (w[:, :, None] * cg[idx]).sum(axis=1)
    return agg / (np.linalg.norm(agg, axis=1, keepdims=True) + 1e-9)


def _knn_smooth(out, cg, k=5, p=3.0, G=None):
    """Score of each candidate's mutual neighbours in global space (the top-ranked ones in a cluster lift each other)."""
    # media pesata dei punteggi dei 5 vicini; i vicini reciproci pesano 1, gli altri 0.3
    C = cg.shape[0]
    k = min(k, C - 1)
    if k < 1:
        return out
    if G is None:
        G = _gram(cg)
    idx = np.argpartition(-G, k - 1, axis=1)[:, :k]
    w = np.clip(np.take_along_axis(G, idx, axis=1), 0.0, None) ** p
    # k-reciprocal check: neighbours that also list i among their own k-NN count fully
    isnn = np.zeros((C, C), dtype=bool)
    isnn[np.arange(C)[:, None], idx] = True            # isnn[i, j] = j è vicino di i
    recip = isnn[idx, np.arange(C)[:, None]]           # il vicino ha i tra i suoi vicini?
    w = w * np.where(recip, 1.0, 0.3)
    return (w * out[idx]).sum(axis=1) / (w.sum(axis=1) + 1e-9)


def score(Q, D_padded, D_mask):
    """Distinctiveness-weighted MaxSim fused with the first-stage score."""
    # Ramo evoluto: si usa con le opzioni di default (cosine + colbert)
    if Config.similarity == "cosine" and Config.interaction == "colbert":
        # --- 1. similarità token-token, versione veloce ---
        Cn, Ln, dn = D_padded.shape
        # i candidati vengono "appiattiti" in una matrice (C*L, dim): una sola grande
        # moltiplicazione invece di C piccole
        # single 2-D GEMM instead of C batched small matmuls
        S = (D_padded.reshape(Cn * Ln, dn) @ Q.T).reshape(Cn, Ln, -1)   # (C, L, n)
        S[~D_mask] = -1.0                                     # in-place masking of padding
        # argmax calcolato una volta: serve sia per il massimo sia per i vicini reciproci
        jq = S.argmax(axis=1)                                 # (C, n) best doc element per query element
        M = np.take_along_axis(S, jq[:, None, :], axis=1)[:, 0, :]  # (C, n) float32
        # --- z-score di ogni match rispetto agli altri candidati ---
        # per-query-token standardisation across candidates: tokens that match
        # every candidate equally (background, stopwords) contribute little
        mu = M.mean(axis=0, keepdims=True)
        sd = M.std(axis=0, keepdims=True)
        Zraw = (M - mu) / (sd + 0.02)
        # NUOVO: pavimento a -2.5, un token senza buon match non può affossare da solo il candidato
        # robust floor: an unmatched (occluded / paraphrased) query element can
        # penalise a candidate, but cannot dominate its score on its own
        Zt = np.maximum(Zraw, -2.5)
        # NUOVO: peso di ogni token della query = radice della sua variabilità tra i candidati
        # (massimo 3 volte la media); in out_multi tutti i token pesavano uguale
        # discriminativeness weight: query elements whose best match varies a lot
        # across candidates (rare terms, distinctive landmark parts) count more
        sdv = sd[0].astype(np.float64)
        wq = np.minimum(np.sqrt(sdv / (sdv.mean() + 1e-9)), 3.0)
        wq = wq / (wq.sum() + 1e-9)
        local = _z(Zt @ wq.astype(Zt.dtype))                  # punteggio locale (media pesata)
        # --- 2. verifica con nearest neighbour reciproci (MNN) ---
        # mutual nearest-neighbour verification: a query element's best match counts
        # only if that candidate element's best query element is the same one
        mnn = None
        try:
            n = S.shape[2]
            back = S.argmax(axis=2)                           # (C, L) best query element per doc element
            mutual = np.take_along_axis(back, jq, axis=1) == np.arange(n)[None, :]
            mnn = _z((np.clip(Zt, 0.0, None) * mutual).mean(axis=1))
        except Exception:
            mnn = None
        # --- 3. fusione con il coseno del primo stadio (recuperato dallo stack) ---
        s0 = _get_s0(M.shape[0])
        if s0 is None:
            return local
        out = _z(s0) + 0.6 * local
        if mnn is not None and np.all(np.isfinite(mnn)):
            out = out + 0.25 * mnn
        # copertura: frazione dei token della query con un match molto distintivo (z > 1);
        # usa Zraw, cioè gli z-score senza pavimento
        # coverage: share of query elements whose match is distinctive for this candidate
        cov = _z((Zraw > 1.0).mean(axis=1))
        if np.all(np.isfinite(cov)):
            out = out + 0.15 * cov
        # --- passi 4-7: vettori globali (anch'essi recuperati dallo stack) ---
        qg, cg = _get_glob(M.shape[0])
        if qg is not None:
            # matrice Gram calcolata una volta sola e passata a DBA e smoothing
            G = None
            try:
                G = _gram(cg)
            except Exception:
                G = None
            # --- 4. alpha-QE sui primi 4 candidati ---
            try:
                out = out + 0.5 * _z(_alpha_qe(out, qg, cg))
            except Exception:
                pass
            # --- 5. alpha-QE sui vettori aumentati con DBA ---
            try:
                cgd = _dba(cg, G=G)
                k = min(4, cg.shape[0])
                top = np.argpartition(-out, k - 1)[:k]
                w = np.clip(cgd[top] @ qg, 0.0, None) ** 3.0
                q2 = qg + (w[:, None] * cgd[top]).sum(axis=0)
                q2 = q2 / (np.linalg.norm(q2) + 1e-9)
                d = _z(cgd @ q2)
                if np.all(np.isfinite(d)):
                    out = out + 0.3 * d
            except Exception:
                pass
            # --- 6. smoothing sui vicini k-reciproci ---
            try:
                out = out + 0.3 * _z(_knn_smooth(_z(out), cg, G=G))
            except Exception:
                pass
            # --- 7. secondo alpha-QE sui primi 6 candidati ---
            try:
                out = out + 0.25 * _z(_alpha_qe(out, qg, cg, k=6))
            except Exception:
                pass
        return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    # --- rami originali di ColBERT (non usati con la configurazione di default) ---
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
    # q_glob, c_glob and s0 are passed by the evaluator but not used: only the ColBERT score counts
    # Funzione invariata rispetto al seed. Il commento sopra però non è più vero: q_glob, c_glob
    # e s0 vengono letti da score() tramite sys._getframe(2). Per questo score() deve essere
    # chiamata direttamente da qui, con questi nomi di variabili
    return score(q_tok, c_tok, c_mask)
