"""
Seed program: re-ranking with MaxSim (late interaction) on PRE-EXTRACTED token vectors.

For each query the evaluator calls  rerank(q_tok, q_glob, c_tok, c_mask, c_glob, s0)  with
    q_tok  : (n, dim)     token vectors of the query (L2-normalised)
    q_glob : (dim,)       global vector of the query (mean pooling, L2-normalised)
    c_tok  : (C, L, dim)  token vectors of the C candidate documents, zero-padded to L
    c_mask : (C, L)       True for real tokens, False for padding
    c_glob : (C, dim)     global vectors of the candidates
    s0     : (C,)         first-stage scores (cosine between global vectors)
and expects a (C,) array of scores: higher = more relevant.
The candidates are the top-C documents of the first stage; the final ranking keeps the
best 100 of them by the returned scores.

Seed behaviour = pure MaxSim (ColBERT): for each query token, the best similarity
with the tokens of the document, summed over the query tokens.
"""
# Programma evoluto da Opus nel primo esperimento (cartella out_opus):
# partenza dal seed MaxSim (initial_program.py), evoluzione solo sui testi (NFCorpus + SciFact).
# La docstring qui sopra è rimasta quella del seed; il comportamento reale è descritto qui:
#   match:     MaxSim "morbido" (mix di massimo e soft-max) + copertura inversa documento->query
#   aggregate: i token della query pesano di più se distinguono bene i candidati
#   combine:   fusione con il coseno del primo stadio, pseudo-relevance feedback sui vettori
#              globali e smoothing sui candidati vicini
# Quindi, a differenza del seed, il programma usa anche i vettori globali (q_glob, c_glob, s0).
# I commenti in inglese sono quelli aggiunti da Opus

import numpy as np


# EVOLVE-BLOCK-START
class Config:
    # Parametri aggiunti dall'evoluzione (i commenti inglesi sono quelli scritti da Opus)
    soft_temp = 0.05      # temperature of the soft maximum over document tokens
    soft_mix = 0.25       # share of soft-max (vs hard max) in the token match
    weight_power = 0.5    # strength of discriminative query-token weighting
    weight_mix = 0.7      # share of discriminative weights (rest uniform)
    alpha_global = 0.6    # weight of the (z-scored) first-stage score in the fusion
    rank_eps = 0.02       # tiny prior from the first-stage order (stability)
    prf_k = 10            # pseudo-relevance feedback: top-k docs forming the centroid
    prf_beta = 0.35       # weight of the PRF (centroid similarity) signal
    cov_beta = 0.15       # weight of reverse-MaxSim (doc->query coverage)
    nn_k = 5              # neighbours used for score smoothing (cluster hypothesis)
    nn_beta = 0.25        # weight of the neighbour-smoothed score
    nn_temp = 0.05        # softmax temperature over neighbour similarities
    # variabile "di appoggio": match() salva qui la copertura inversa perché combine() possa
    # usarla. È un modo indiretto di passare dati tra funzioni, dato che rerank (fuori dal
    # blocco evolutivo) non può essere modificata e non passa questo valore
    _last_cov = None


def _z(x):
    """z-score: sottrae la media e divide per la deviazione standard. Serve a mettere sulla
    stessa scala punteggi diversi (MaxSim, coseno, copertura...) prima di sommarli."""
    x = np.asarray(x, dtype=np.float64)
    s = x.std()
    return (x - x.mean()) / (s + 1e-9)


def token_similarities(q_tok, c_tok):
    """(n, dim) x (C, L, dim) -> (C, n, L) similarities between query and document tokens."""
    # invariata rispetto al seed: tutti i coseni token della query x token dei documenti
    return np.einsum("nd,cld->cnl", q_tok, c_tok)


def match(sims, c_mask):
    """EVOLVE: how each query token is matched in a document. (C, n, L) -> (C, n)."""
    # --- copertura inversa (reverse MaxSim) ---
    # per ogni token del documento, la similarità con il token della query più vicino;
    # la media sui token reali dice quanta parte del documento "parla" della query
    # reverse MaxSim: how well each real doc token/patch is explained by the query
    rev = sims.max(axis=1)  # (C, L)
    m = c_mask.astype(np.float64)
    Config._last_cov = (rev * m).sum(axis=1) / np.maximum(m.sum(axis=1), 1.0)
    # --- match dei token della query ---
    sims = np.where(c_mask[:, None, :], sims, -np.inf)  # ignore padding
    hard = sims.max(axis=2)   # massimo classico di MaxSim
    # soft-max (log-sum-exp con temperatura bassa): considera anche gli altri token simili,
    # non solo il migliore; la sottrazione di log(n_tok) evita di premiare i documenti lunghi
    t = Config.soft_temp
    z = (sims - hard[:, :, None]) / t          # sottrarre il massimo rende stabile l'esponenziale
    lse = np.log(np.exp(z).sum(axis=2) + 1e-12)
    n_tok = np.maximum(c_mask.sum(axis=1), 1)[:, None]
    soft = hard + t * (lse - np.log(n_tok))  # length-normalised soft max (<= hard)
    # risultato: 75% massimo classico + 25% soft-max
    out = (1 - Config.soft_mix) * hard + Config.soft_mix * soft
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def aggregate(best, q_tok):
    """EVOLVE: how the per-token matches are combined into one score. (C, n) -> (C,)."""
    # Discriminative weighting: query tokens whose match varies across candidates
    # carry information; tokens matched equally everywhere (stopwords/background) don't.
    # Peso di ogni token della query = quanto varia il suo match tra i candidati (deviazione
    # standard): un token che trova lo stesso valore in tutti i documenti non aiuta a ordinarli
    std = best.std(axis=0)
    w = std / (std.mean() + 1e-9)                  # pesi relativi, media 1
    w = np.clip(w, 0.0, 3.0) ** Config.weight_power   # limitati a 3 e "ammorbiditi" con la radice
    w = Config.weight_mix * w + (1 - Config.weight_mix)   # 70% peso discriminativo + 30% uniforme
    w = w / (w.sum() + 1e-9) * best.shape[1]       # rinormalizzati in modo che sommino a n
    # somma pesata dei match (nel seed era una somma semplice)
    return (best * w[None, :]).sum(axis=1)


def combine(late, s0, q_glob, c_glob):
    """EVOLVE: how the late-interaction score is combined with the global/first-stage signal."""
    C = len(s0)
    # piccolo "prior" di posizione: il primo candidato del primo stadio vale 0, l'ultimo quasi -1
    order = np.argsort(-np.asarray(s0))
    rank_prior = np.empty(C)
    rank_prior[order] = -np.arange(C) / max(C, 1)
    # --- 1. fusione: MaxSim + 0.6 * coseno del primo stadio (entrambi in z-score) ---
    base = _z(late) + Config.alpha_global * _z(s0)
    # --- 2. aggiunta della copertura inversa calcolata in match() ---
    cov = Config._last_cov
    if cov is not None and np.shape(cov) == (C,):
        base = base + Config.cov_beta * _z(cov)
    base = np.nan_to_num(base, nan=0.0, posinf=0.0, neginf=0.0)
    # --- 3. pseudo-relevance feedback (stile Rocchio) sui vettori globali ---
    # si assume che i primi k candidati siano rilevanti: il loro centroide (pesato per punteggio)
    # più metà del vettore della query forma una "query espansa"; i candidati simili a questa
    # vengono premiati. Il procedimento si ripete due volte (peso 1 e poi 0.5)
    # Rocchio-style pseudo-relevance feedback on global vectors (modality-agnostic)
    k = int(min(Config.prf_k, C))
    G = np.asarray(c_glob, dtype=np.float64)
    qg = np.asarray(q_glob, dtype=np.float64)
    first = base
    for r, scale in enumerate((1.0, 0.5)):
        if k < 2:
            break
        top = np.argsort(-base)[:k]                     # primi k candidati attuali
        wt = np.exp(base[top] - base[top].max())        # pesi softmax sui loro punteggi
        wt = wt / wt.sum()
        cent = (G[top] * wt[:, None]).sum(axis=0)       # centroide pesato dei loro vettori globali
        cent = cent / (np.linalg.norm(cent) + 1e-9) + 0.5 * qg   # + metà della query originale
        cent = cent / (np.linalg.norm(cent) + 1e-9)
        base = (first if r == 0 else base) + scale * Config.prf_beta * _z(G @ cent)
    # --- 4. smoothing sui vicini (ipotesi dei cluster) ---
    # i documenti rilevanti tendono a somigliarsi: ogni candidato riceve una parte del punteggio
    # dei suoi 5 candidati più simili (similarità tra vettori globali, pesi softmax)
    # Neighbour smoothing: relevant docs cluster, so pull up docs whose
    # nearest candidates (in global space) score well.
    kn = int(min(Config.nn_k, C - 1))
    if kn >= 1:
        S = G @ G.T                                     # similarità tra tutti i candidati
        np.fill_diagonal(S, -np.inf)                    # un candidato non è vicino di sé stesso
        nb = np.argpartition(-S, kn - 1, axis=1)[:, :kn]   # indici dei 5 vicini più simili
        ns = np.take_along_axis(S, nb, axis=1)
        nw = np.exp((ns - ns.max(axis=1, keepdims=True)) / Config.nn_temp)
        nw = nw / (nw.sum(axis=1, keepdims=True) + 1e-12)
        zb = _z(base)
        smooth = (zb[nb] * nw).sum(axis=1)              # media pesata dei punteggi dei vicini
        base = zb + Config.nn_beta * _z(smooth)
    # --- 5. punteggio finale + piccolo prior dell'ordine iniziale (rompe i pareggi in modo stabile) ---
    score = np.nan_to_num(base, nan=0.0, posinf=0.0, neginf=0.0) + Config.rank_eps * rank_prior
    return np.nan_to_num(score, nan=0.0, posinf=0.0, neginf=0.0)
# EVOLVE-BLOCK-END


def rerank(q_tok, q_glob, c_tok, c_mask, c_glob, s0):
    # invariata rispetto al seed: i quattro passi in sequenza
    sims = token_similarities(q_tok, c_tok)
    best = match(sims, c_mask)
    late = aggregate(best, q_tok)
    return combine(late, s0, q_glob, c_glob)
