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
# Programma evoluto da Opus nell'esperimento sulle sole immagini:
# partenza dal seed MaxSim (initial_program.py), evoluzione solo su ROxford (patch DINOv2).
# La docstring qui sopra è rimasta quella del seed; il comportamento reale è descritto qui:
#   token_similarities: query expansion a livello di patch (le patch della query vengono
#                       arricchite con le patch corrispondenti dei candidati migliori)
#   match:     MaxSim con tre correzioni prese dal retrieval di immagini classico:
#              nearest neighbour reciproci, ratio test di Lowe, "cancello" sulla distintività
#   aggregate: pesi IDF sulle patch della query + evidenza di contrasto + evidenza "inlier"
#   combine:   fusione con il coseno [CLS], alpha-QE sui vettori globali e diffusione sui vicini
#              (con vicini k-reciproci), ripetute per 2 giri
# Come nel caso testo, il programma usa anche i vettori globali (q_glob, c_glob, s0).
# I commenti in inglese sono quelli scritti da Opus; quelli in italiano sono aggiunti dopo.

import numpy as np


# EVOLVE-BLOCK-START
class Config:
    # Parametri aggiunti dall'evoluzione (25, più eps; altre costanti sono scritte nel codice)
    non_mutual_weight = 0.5   # down-weight of non-mutual nearest-neighbour matches
    contrast_weight = 1.0     # weight of the "above candidate-average" evidence
    late_weight = 0.8         # weight of local (z-scored) score in the fusion
    global_weight = 1.0       # weight of global (z-scored) first-stage score
    gate_center = 2.0         # z-score (within candidate) at which a match counts half
    gate_temp = 0.5           # softness of the match gate
    idf_temp = 0.05           # temperature for query-token redundancy
    qe_k = 6                  # number of top candidates for query expansion
    qe_alpha = 3.0            # alpha-QE exponent
    qe_weight = 0.7           # weight of expanded-query global score
    diff_k = 5                # neighbours used for diffusion-like smoothing
    diff_weight = 0.4         # weight of the smoothing term
    aff_power = 3.0           # sharpening of candidate-candidate affinities
    qe_conf_temp = 1.0        # temperature of confidence weighting in QE
    rounds = 2                # number of QE/diffusion refinement rounds
    round_decay = 0.5         # weight multiplier for later rounds
    inlier_weight = 0.3       # weight of the distinctive-match (inlier-like) evidence
    tqe_k = 3                 # top candidates used for token-level query expansion
    tqe_alpha = 3.0           # alpha exponent for token-level QE weights
    tqe_weight = 0.5          # strength of token-level QE
    ratio_q = 0.3             # quantile of the per-query ratio distribution used as gate centre
    ratio_temp_scale = 0.5    # gate softness as a fraction of the ratio spread
    ratio_weight = 0.6        # strength of the ratio-test modulation
    recip_k = 10              # neighbourhood size for k-reciprocal affinity
    recip_bonus = 0.5         # extra affinity for reciprocal neighbours
    eps = 1e-8                # piccola costante per evitare divisioni per zero


def _dot(q, c_tok):
    """(n, dim) x (C, L, dim) -> (C, n, L) using a single BLAS matmul in float32."""
    # Stesso risultato dell'einsum del seed, ma più veloce: i candidati vengono "appiattiti"
    # in un'unica matrice (C*L, dim) e moltiplicati in una sola operazione
    C, L, dim = c_tok.shape
    flat = np.ascontiguousarray(c_tok, dtype=np.float32).reshape(C * L, dim)
    out = flat @ np.ascontiguousarray(q, dtype=np.float32).T        # (C*L, n)
    return out.reshape(C, L, -1).transpose(0, 2, 1)


def token_similarities(q_tok, c_tok, s0=None):
    """(n, dim) x (C, L, dim) -> (C, n, L) similarities between query and document tokens.
    Token-level alpha query expansion: each query token is enriched with its mutual
    nearest-neighbour tokens in the top preliminary candidates."""
    # 1. similarità iniziali patch-query x patch-candidati
    sims = _dot(q_tok, c_tok)
    C, n, L = sims.shape
    k = min(Config.tqe_k, C)
    if k < 1 or Config.tqe_weight <= 0 or n == 0 or L == 0:
        return sims
    # questa funzione non riceve c_mask: il padding viene riconosciuto come righe tutte a zero
    pad = ~np.any(c_tok != 0, axis=2)                       # (C, L) padding rows
    s = np.where(pad[:, None, :], -np.inf, sims)
    # 2. per ogni patch della query, la patch più simile in ogni candidato
    arg = s.argmax(axis=2)                                  # (C, n)
    best = np.take_along_axis(s, arg[:, :, None], axis=2)[:, :, 0]
    best = np.where(np.isfinite(best), best, 0.0)
    # 3. match reciproco: anche la patch del candidato ha come migliore quella patch della query
    back = s.argmax(axis=1)                                 # (C, L)
    mutual = np.take_along_axis(back, arg, axis=1) == np.arange(n)[None, :]
    # 4. i k=3 candidati con match medio più alto (stima preliminare dei più rilevanti)
    top = np.argsort(-best.mean(axis=1))[:k]
    # 5. query expansion: ogni patch della query viene sommata alle sue patch corrispondenti
    #    nei 3 candidati migliori, solo se il match è reciproco, con peso = similarità^3
    #    (alpha-QE: i match forti contano molto più di quelli deboli)
    d = c_tok[top[:, None], arg[top]].astype(np.float64)    # (k, n, dim)
    w = np.where(mutual[top], np.clip(best[top], 0.0, None) ** Config.tqe_alpha, 0.0)
    q2 = q_tok.astype(np.float64) + Config.tqe_weight * (w[:, :, None] * d).sum(axis=0) / k
    q2 = q2 / (np.linalg.norm(q2, axis=1, keepdims=True) + Config.eps)
    # 6. le similarità vengono ricalcolate con la query espansa
    out = _dot(q2, c_tok).astype(np.float64)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def match(sims, c_mask):
    """EVOLVE: how each query token is matched in a document. (C, n, L) -> (C, n)."""
    # media e deviazione standard delle similarità di ogni patch della query con tutte le
    # patch di un candidato: servono a capire se il match migliore "spicca" o no
    # distinctiveness of a match: its z-score w.r.t. all doc tokens for that query token
    m = c_mask[:, None, :].astype(np.float64)
    cnt = np.maximum(m.sum(axis=2), 1.0)
    mu = (sims * m).sum(axis=2) / cnt
    sd = np.sqrt((((sims - mu[:, :, None]) ** 2) * m).sum(axis=2) / cnt) + Config.eps
    sims = np.where(c_mask[:, None, :], sims, -np.inf)  # ignore padding
    # --- ratio test di Lowe (versione "morbida") ---
    # rapporto tra secondo e primo match nello stesso candidato: se sono quasi uguali il
    # match è ambiguo (es. finestre ripetute di un edificio) e vale meno
    # soft Lowe ratio test: second-best vs best match in the same document
    L = sims.shape[2]
    if L >= 2:
        top2 = np.partition(sims, L - 2, axis=2)[:, :, -2:]   # i due valori più alti
        b1 = np.where(np.isfinite(top2[:, :, 1]), top2[:, :, 1], 0.0)   # migliore
        b2 = np.where(np.isfinite(top2[:, :, 0]), top2[:, :, 0], 0.0)   # secondo
        ratio = np.clip(b2, 0.0, None) / (np.clip(b1, 0.0, None) + 1e-6)
        # soglia adattiva: invece di un valore fisso (0.8 nel SIFT classico) usa il 30° percentile
        # dei rapporti di questa query, con morbidezza proporzionale alla loro dispersione
        # adaptive centre/temperature: calibrated on this query's own ratio distribution
        rc = np.quantile(ratio, Config.ratio_q)
        rt = Config.ratio_temp_scale * (ratio.std() + 1e-6)
        rg = 1.0 / (1.0 + np.exp(-np.clip((rc - ratio) / rt, -50, 50)))   # sigmoide: 1 = match unico
        rmod = 1.0 + Config.ratio_weight * (rg - 0.5)   # moltiplicatore tra 0.7 e 1.3
    else:
        rmod = 1.0
    # --- MaxSim con nearest neighbour reciproci ---
    arg = sims.argmax(axis=2)                       # (C, n) best doc token per query token
    best = np.take_along_axis(sims, arg[:, :, None], axis=2)[:, :, 0]
    back = sims.argmax(axis=1)                      # (C, L) best query token per doc token
    n = sims.shape[1]
    mutual = np.take_along_axis(back, arg, axis=1) == np.arange(n)[None, :]
    best = np.where(np.isfinite(best), best, 0.0)
    w = np.where(mutual, 1.0, Config.non_mutual_weight)   # match non reciproci valgono la metà
    # --- "cancello" sulla distintività ---
    # z-score del match migliore rispetto alle altre patch del candidato: se supera ~2
    # deviazioni standard il match è distintivo e il peso sale (da 0.5 fino a 1.5)
    zt = (best - mu) / sd
    gate = 1.0 / (1.0 + np.exp(-np.clip((zt - Config.gate_center) / Config.gate_temp, -50, 50)))
    # match finale = similarità x reciprocità x distintività x ratio test
    return best * w * (0.5 + gate) * rmod


def aggregate(best, q_tok):
    """EVOLVE: how the per-token matches are combined into one score. (C, n) -> (C,)."""
    # --- peso IDF sulle patch della query ---
    # patch della query molto simili a tante altre patch della query (cielo, muri uniformi,
    # strutture ripetute) sono ridondanti e pesano meno (concetto simile alla "burstiness")
    # IDF-like weight: query tokens redundant with many other query tokens count less
    qq = q_tok @ q_tok.T
    red = np.exp((qq - 1.0) / Config.idf_temp).sum(axis=1)   # >= 1
    iw = 1.0 / red
    iw = iw / (iw.sum() + Config.eps)
    # --- 1. evidenza di base: media pesata dei match ---
    # base evidence: weighted average match quality; tokens whose match varies across
    # candidates (discriminative) count more than tokens matched equally everywhere
    spread = best.std(axis=0)
    dw = 0.5 + spread / (spread.mean() + Config.eps)
    dw = np.clip(dw, 0.5, 1.5) * iw        # peso discriminativo (0.5-1.5) x peso IDF
    dw = dw / (dw.sum() + Config.eps)
    base = best @ dw
    # --- 2. evidenza di contrasto: quanto il match supera quello medio degli altri candidati ---
    # contrastive evidence: how much better than the typical candidate each token matches
    # (tokens matching every candidate equally well, e.g. background, carry no information)
    contrast = np.clip(best - best.mean(axis=0, keepdims=True), 0.0, None) @ iw
    # --- 3. evidenza "inlier": conta le patch con un match nettamente sopra la norma ---
    # idea simile agli inlier della verifica geometrica; le patch che fanno "hit" in molti
    # candidati ricevono un IDF basso (sono sfondo, non l'oggetto cercato)
    # inlier-like evidence: matches clearly above this token's typical match across candidates,
    # weighted by an IDF over candidates (tokens matched strongly everywhere are background)
    mu_c = best.mean(axis=0, keepdims=True)
    sd_c = best.std(axis=0, keepdims=True) + Config.eps
    hit = 1.0 / (1.0 + np.exp(-((best - mu_c) / sd_c - 1.0) / 0.3))      # (C, n) soft inlier
    df = hit.sum(axis=0) + 1.0                      # in quanti candidati la patch fa "hit"
    idf = np.log((best.shape[0] + 1.0) / df)        # IDF classico: log(N / frequenza)
    idf = np.clip(idf, 0.0, None) * iw
    idf = idf / (idf.sum() + Config.eps)
    inl = hit @ idf
    # punteggio locale = base + contrasto + 0.3 * inlier
    return base + Config.contrast_weight * contrast + Config.inlier_weight * inl


def combine(late, s0, q_glob, c_glob):
    """EVOLVE: how the late-interaction score is combined with the global/first-stage signal."""
    def z(x):
        # z-score: porta punteggi diversi sulla stessa scala prima di sommarli
        x = np.asarray(x, dtype=np.float64)
        return (x - x.mean()) / (x.std() + Config.eps)

    # --- 1. fusione: 0.8 * punteggio locale + 1.0 * coseno [CLS] ---
    s1 = Config.late_weight * z(late) + Config.global_weight * z(s0)
    s1 = np.nan_to_num(s1, nan=0.0, posinf=0.0, neginf=0.0)
    C = s1.shape[0]
    if C < 3:
        return s1
    # vettori [CLS] rinormalizzati
    cg = np.asarray(c_glob, dtype=np.float64)
    cg = cg / (np.linalg.norm(cg, axis=1, keepdims=True) + Config.eps)
    qg = np.asarray(q_glob, dtype=np.float64)
    qg = qg / (np.linalg.norm(qg) + Config.eps)
    k = min(Config.qe_k, C)
    kd = min(Config.diff_k, C)
    qcos = np.clip(cg @ qg, 0.0, None)                 # coseno query-candidato (solo positivo)
    # --- affinità tra candidati, rinforzate per i vicini k-reciproci ---
    # due candidati sono k-reciproci se ciascuno è tra i 10 più simili dell'altro:
    # è un segnale più affidabile della semplice similarità
    cc = cg @ cg.T                                     # (C, C) candidate affinities
    kr = min(Config.recip_k, C - 1)
    nn = np.argsort(-cc, axis=1)[:, :kr + 1]
    knn = np.zeros((C, C), dtype=bool)
    knn[np.arange(C)[:, None], nn] = True
    recip = knn & knn.T
    # affinità al cubo (enfatizza le coppie molto simili) e +50% se reciproche
    affs = np.clip(cc, 0.0, None) ** Config.aff_power * (1.0 + Config.recip_bonus * recip)

    score = s1
    wr = 1.0
    # due giri di raffinamento; il secondo pesa la metà (round_decay)
    for _ in range(max(1, Config.rounds)):
        order = np.argsort(-score)
        # --- 2. alpha query expansion sui vettori globali ---
        # la query viene sommata ai [CLS] dei 6 candidati migliori, pesati per
        # (similarità con la query)^3 e per la fiducia del punteggio attuale
        # alpha query expansion, weighted by similarity and re-ranking confidence
        top = order[:k]
        conf = np.exp((score[top] - score[top].max()) / Config.qe_conf_temp)
        wq = (qcos[top] ** Config.qe_alpha) * conf
        qe = qg + (wq[:, None] * cg[top]).sum(axis=0)
        qe = qe / (np.linalg.norm(qe) + Config.eps)
        s_qe = cg @ qe                                 # similarità con la query espansa

        # --- 3. diffusione: premia i candidati molto simili ai 5 migliori attuali ---
        # diffusion-like smoothing with sharpened affinities to confident top candidates
        topd = order[:kd]
        wd = np.exp(score[topd] - score[topd].max())
        s_diff = (affs[:, topd] * wd[None, :]).sum(axis=1) / (wd.sum() + Config.eps)

        # aggiornamento: punteggio fuso + QE + diffusione + quanto accumulato nei giri precedenti
        score = s1 + wr * (Config.qe_weight * z(s_qe) + Config.diff_weight * z(s_diff)) \
            + (score - s1)
        score = np.nan_to_num(score, nan=0.0, posinf=0.0, neginf=0.0)
        wr *= Config.round_decay
    return np.nan_to_num(score, nan=0.0, posinf=0.0, neginf=0.0)
# EVOLVE-BLOCK-END


def rerank(q_tok, q_glob, c_tok, c_mask, c_glob, s0):
    # invariata rispetto al seed: i quattro passi in sequenza
    sims = token_similarities(q_tok, c_tok)
    best = match(sims, c_mask)
    late = aggregate(best, q_tok)
    return combine(late, s0, q_glob, c_glob)
