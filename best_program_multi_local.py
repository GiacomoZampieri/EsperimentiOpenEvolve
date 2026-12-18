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
# Programma evoluto da Opus partendo dal seed ColBERT, multi-dominio, con il VINCOLO
# SOLO-LOCALE (cartella out_multi_local, config_claude_multi_local.yaml,
# evaluator_multi_local.py, random_seed 42). La docstring qui sopra è quella del seed.
#
# L'evaluator solo-locale impedisce di usare i vettori globali: controlla il codice (niente
# sys, getattr, nomi q_glob/c_glob/s0 nel blocco...), azzera i globali passati a rerank e
# mescola l'ordine dei candidati. Per questo, a differenza degli altri run con il seed
# ColBERT, qui rerank è rimasta quella del seed e il programma usa davvero solo i token.
#
# Struttura: Opus ha lasciato intatta l'interfaccia del seed (Config.similarity sceglie il
# metodo) e ha aggiunto quattro metodi nuovi come nuove "similarity". Quello attivo è
# "centered_qe"; gli altri tre (hybrid, centered_w, centered_burst) sono varianti provate
# durante l'evoluzione e rimaste nel file, ma con questa Config non vengono eseguite.
#
# Metodo attivo (centered_qe_score):
#   1. centratura: si toglie metà del vettore medio di tutti i candidati (lo "sfondo" comune)
#   2. MaxSim selettivo: somma dei massimi + somma dei massimi positivi al cubo (stile ASMK)
#   3. espansione lato candidati: i candidati simili ai primi 5 vengono premiati (simile ad
#      alpha-QE, ma fatto con descrittori ottenuti dalla media dei token, non con i globali)
# I commenti in inglese sono quelli del file (seed o Opus); quelli in italiano sono aggiunti dopo.

import numpy as np


# EVOLVE-BLOCK-START
class Config:
    # options of the original ColBERTConfig used by the scoring code
    # metodo usato: con "centered_qe" score() chiama centered_qe_score
    similarity = "centered_qe"  # 'centered_qe' (centred selective MaxSim + candidate-side expansion),
                               # 'centered_burst', 'centered_w', 'hybrid', 'cosine' or 'l2'
    # --- parametri usati dal metodo attivo (centered_qe) ---
    center_alpha = 0.5       # fraction of the shared candidate mean removed from every vector
    select_beta = 1.0        # weight of the selective (cubed, positive) match term
    select_p = 3.0           # selectivity exponent (ASMK-style)
    qe_k = 5                 # number of top candidates used for the expansion
    qe_beta = 0.5            # weight of the expansion term
    qe_temp = 1.0            # softmax temperature on standardised first scores
    # --- parametri usati solo dalle varianti non attive ---
    burst_tau = 0.6          # centred cosine above which two query vectors count as "the same"
    gamma_q = 0.5            # query-side burstiness exponent (repeated query vectors)
    gamma_d = 0.5            # doc-side exponent (many query vectors sharing one best doc vector)
    mnn_beta = 0.2           # bonus for mutual nearest-neighbour matches
    w_clip = (0.5, 2.0)      # range of the cross-candidate discriminativeness weights
    # --- opzioni originali di ColBERT (invariate) ---
    interaction = "colbert"  # 'colbert' (sum of all maxima) or 'flipr' (sum of the top-k maxima)
    query_maxlen = None      # flipr: number of "original" query tokens (None = all of them);
                             # the original code requires 64 and treats the rest as expansion tokens
    flipr_k2 = 8             # flipr: top-k over the query tokens beyond query_maxlen
    pad_value = -9999.0      # value given to padding before the max (as in the original)


# --- funzioni originali di ColBERT: invariate, non usate con similarity = "centered_qe" ---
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


def _z(x):
    """z-score (media 0, deviazione standard 1): mette punteggi diversi sulla stessa scala."""
    x = np.asarray(x, dtype=np.float64)
    s = x.std()
    return (x - x.mean()) / (s + 1e-9)


# --- VARIANTE NON ATTIVA 1: hybrid ---
def hybrid_score(Q, D_padded, D_mask):
    """Pooled cosine + candidate-standardised MaxSim, using only local vectors."""
    # Ricostruisce un "coseno globale" facendo la media dei token (mean pooling), poi lo fonde
    # con MaxSim standardizzato. Con E5 la media dei token è quasi identica al vettore globale:
    # è un modo lecito (usa solo i token) di riottenere il segnale globale vietato
    Q = Q.astype(np.float32)
    D = D_padded.astype(np.float32)
    m = D_mask.astype(np.float32)                              # (C, L)
    cnt = np.maximum(m.sum(axis=1, keepdims=True), 1.0)        # (C, 1)

    # 1) pooled (mean) descriptors -> recovers a "global-like" cosine
    qm = Q.mean(axis=0)
    qm = qm / (np.linalg.norm(qm) + 1e-9)
    cm = (D * m[:, :, None]).sum(axis=1) / cnt                 # (C, dim)
    cm = cm / (np.linalg.norm(cm, axis=1, keepdims=True) + 1e-9)
    g = cm @ qm                                                # (C,)

    # 2) MaxSim with per-query-vector standardisation across candidates
    S = D @ Q.T                                                # (C, L, n)
    S = np.where(D_mask[:, :, None], S, -np.inf)
    M = S.max(axis=1)                                          # (C, n)
    M = np.where(np.isfinite(M), M, 0.0)
    mu = M.mean(axis=0, keepdims=True)
    sd = M.std(axis=0, keepdims=True)
    sd = np.maximum(sd, np.median(sd) * 0.5 + 1e-6)            # cap the gain of uninformative vectors
    ms = ((M - mu) / sd).mean(axis=1)                          # (C,)

    out = _z(g) + 0.5 * _z(ms)
    return np.where(np.isfinite(out), out, -1e9)


# --- VARIANTE NON ATTIVA 2: centered_w ---
def centered_w_score(Q, D_padded, D_mask):
    """Centred MaxSim (shared candidate component removed), each query vector weighted by how
    much its best match varies across candidates, plus a mutual-NN bonus. Local vectors only."""
    # MaxSim centrato + pesi discriminativi sui token della query + bonus per i match reciproci
    Q = Q.astype(np.float32)
    D = D_padded.astype(np.float32)
    m = D_mask.astype(np.float32)
    n = Q.shape[0]
    mu = (D * m[:, :, None]).sum(axis=(0, 1)) / max(float(m.sum()), 1.0)
    mu = Config.center_alpha * mu
    Qc = Q - mu[None, :]
    Qc /= np.linalg.norm(Qc, axis=1, keepdims=True) + 1e-9
    Dc = D - mu[None, None, :]
    Dc /= np.linalg.norm(Dc, axis=2, keepdims=True) + 1e-9
    S = Dc @ Qc.T                                              # (C, L, n)
    S = np.where(D_mask[:, :, None], S, -np.inf)
    jbest = S.argmax(axis=1)                                   # (C, n)
    M = np.take_along_axis(S, jbest[:, None, :], axis=1)[:, 0, :]
    M = np.where(np.isfinite(M), M, 0.0)

    # discriminativeness of each query vector across the candidates
    sd = M.std(axis=0)
    w = np.clip(sd / (np.median(sd) + 1e-6), Config.w_clip[0], Config.w_clip[1])
    w = w / (w.mean() + 1e-9)

    # mutual nearest neighbours
    ibest = S.argmax(axis=2)                                   # (C, L)
    back = np.take_along_axis(ibest, jbest, axis=1)            # (C, n)
    mutual = (back == np.arange(n)[None, :]).astype(np.float32)

    out = ((M + Config.mnn_beta * mutual * np.maximum(M, 0.0)) * w[None, :]).sum(axis=1)
    return np.where(np.isfinite(out), out, -1e9)


# --- VARIANTE NON ATTIVA 3: centered_burst ---
def centered_burst_score(Q, D_padded, D_mask):
    """Centred MaxSim with burstiness normalisation on both sides. Local vectors only."""
    # MaxSim centrato con correzione della "burstiness" (elementi ripetuti) da entrambi i lati:
    # token della query con molti quasi-duplicati pesano meno, e anche i token del documento
    # che fanno da migliore match per molti token della query
    Q = Q.astype(np.float32)
    D = D_padded.astype(np.float32)
    m = D_mask.astype(np.float32)
    C, L, _ = D.shape
    n = Q.shape[0]
    mu = Config.center_alpha * ((D * m[:, :, None]).sum(axis=(0, 1)) / max(float(m.sum()), 1.0))
    Qc = Q - mu[None, :]
    Qc /= np.linalg.norm(Qc, axis=1, keepdims=True) + 1e-9
    Dc = D - mu[None, None, :]
    Dc /= np.linalg.norm(Dc, axis=2, keepdims=True) + 1e-9

    # query-side burstiness: soft count of near-duplicate query vectors (self included)
    G = Qc @ Qc.T                                              # (n, n)
    tau = Config.burst_tau
    cnt_q = np.clip((G - tau) / (1.0 - tau), 0.0, 1.0).sum(axis=1)
    wq = 1.0 / np.maximum(cnt_q, 1.0) ** Config.gamma_q        # (n,)
    wq = wq * (n / (wq.sum() + 1e-9))

    S = Dc @ Qc.T                                              # (C, L, n)
    S = np.where(D_mask[:, :, None], S, -np.inf)
    jbest = S.argmax(axis=1)                                   # (C, n)
    M = np.take_along_axis(S, jbest[:, None, :], axis=1)[:, 0, :]
    M = np.where(np.isfinite(M), M, 0.0)

    # doc-side burstiness: how many query vectors share the same best doc vector
    occ = np.zeros((C, L), dtype=np.float32)
    rows = np.repeat(np.arange(C), n)
    np.add.at(occ, (rows, jbest.ravel()), wq[np.tile(np.arange(n), C)])
    k = np.take_along_axis(occ, jbest, axis=1)                 # (C, n) weighted share count
    wd = 1.0 / np.maximum(k, 1.0) ** Config.gamma_d

    out = (M * wq[None, :] * wd).sum(axis=1)
    return np.where(np.isfinite(out), out, -1e9)


# --- METODO ATTIVO: centered_qe ---
def centered_qe_score(Q, D_padded, D_mask):
    """Centred selective MaxSim, then candidate-side query expansion: candidates similar to
    the top-ranked candidates (pooled centred local vectors) are promoted. Local vectors only."""
    Q = Q.astype(np.float32)
    D = D_padded.astype(np.float32)
    m = D_mask.astype(np.float32)
    C = D.shape[0]
    # --- 1. centratura ---
    # mu = vettore medio di TUTTI i token reali di tutti i candidati: rappresenta la direzione
    # comune (sfondo, parole frequenti). Se ne toglie metà (center_alpha = 0.5) da ogni
    # vettore della query e dei candidati, poi si rinormalizza
    mu = Config.center_alpha * ((D * m[:, :, None]).sum(axis=(0, 1)) / max(float(m.sum()), 1.0))
    Qc = Q - mu[None, :]
    Qc /= np.linalg.norm(Qc, axis=1, keepdims=True) + 1e-9
    Dc = D - mu[None, None, :]
    Dc /= np.linalg.norm(Dc, axis=2, keepdims=True) + 1e-9
    # --- 2. MaxSim selettivo sui vettori centrati ---
    S = Dc @ Qc.T                                              # (C, L, n)
    S = np.where(D_mask[:, :, None], S, -np.inf)
    M = S.max(axis=1)                                          # (C, n) massimo per token della query
    M = np.where(np.isfinite(M), M, 0.0)
    # punteggio = somma dei massimi (MaxSim) + somma dei massimi positivi al cubo.
    # Il cubo (come la funzione di selettività di ASMK) amplifica i match forti e rende
    # quasi nulli quelli deboli: conta di più avere pochi match molto buoni
    s1 = M.sum(axis=1) + Config.select_beta * (np.maximum(M, 0.0) ** Config.select_p).sum(axis=1)
    # eventuali valori non finiti sostituiti con il minimo (protezione)
    s1 = np.where(np.isfinite(s1), s1, s1[np.isfinite(s1)].min() if np.isfinite(s1).any() else 0.0)
    z1 = _z(s1)

    # --- 3. espansione lato candidati (pseudo-relevance feedback solo con i token) ---
    # ogni candidato viene riassunto in un solo vettore: media dei suoi token centrati.
    # (È un sostituto del vettore globale, costruito con i soli token)
    # pooled centred descriptor per candidate
    cnt = np.maximum(m.sum(axis=1, keepdims=True), 1.0)
    P = (Dc * m[:, :, None]).sum(axis=1) / cnt                 # (C, dim)
    P /= np.linalg.norm(P, axis=1, keepdims=True) + 1e-9

    # i primi 5 candidati per punteggio s1 formano un "profilo" (media pesata softmax);
    # i candidati simili a questo profilo vengono premiati
    k = int(min(max(Config.qe_k, 1), C))
    top = np.argsort(-z1)[:k]
    w = np.exp((z1[top] - z1[top].max()) / Config.qe_temp)
    w = w / (w.sum() + 1e-9)
    e = (w[:, None] * P[top]).sum(axis=0)
    e /= np.linalg.norm(e) + 1e-9
    g = P @ e                                                  # (C,) similarità con il profilo

    # --- 4. punteggio finale: MaxSim selettivo + 0.5 * espansione (entrambi in z-score) ---
    out = z1 + Config.qe_beta * _z(g)
    return np.where(np.isfinite(out), out, -1e9)


def score(Q, D_padded, D_mask):
    """Original ColBERT.score: chooses the similarity."""
    # Stessa struttura del seed (sceglie il metodo in base a Config.similarity), con i
    # quattro metodi nuovi aggiunti davanti a quelli originali
    if Config.similarity == "centered_qe":
        return centered_qe_score(Q, D_padded, D_mask)          # <- metodo attivo
    if Config.similarity == "centered_burst":
        return centered_burst_score(Q, D_padded, D_mask)
    if Config.similarity == "centered_w":
        return centered_w_score(Q, D_padded, D_mask)
    if Config.similarity == "hybrid":
        return hybrid_score(Q, D_padded, D_mask)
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
    # Funzione invariata rispetto al seed, e qui il commento è ancora vero: il programma
    # usa solo i token. L'evaluator solo-locale, comunque, azzera q_glob, c_glob e s0 prima di
    # chiamarla, quindi anche se venissero letti non conterrebbero informazione
    return score(q_tok, c_tok, c_mask)
