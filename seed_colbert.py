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
# Secondo seed degli esperimenti: invece del MaxSim scritto da zero (initial_program.py),
# parte dal codice di scoring del repository ufficiale di ColBERT, tradotto da PyTorch a numpy.
# Con la configurazione di default calcola lo stesso MaxSim dell'altro seed, ma:
#   - la struttura è quella del codice reale (score -> colbert_score -> colbert_score_reduce)
#     invece delle quattro funzioni pensate per l'evoluzione (match, aggregate, combine...);
#   - contiene anche le varianti presenti nel codice originale (distanza L2, interazione FLIPR),
#     disattivate di default;
#   - rerank, fuori dal blocco evolutivo, passa a score() solo i token: i vettori globali non
#     arrivano al codice evolvibile.
# I commenti in inglese sono quelli del file originale; quelli in italiano sono aggiunti dopo.

import numpy as np


# EVOLVE-BLOCK-START
class Config:
    # options of the original ColBERTConfig used by the scoring code
    # Opzioni prese dalla configurazione di ColBERT che influenzano solo il calcolo del punteggio
    similarity = "cosine"    # 'cosine' (dot product of normalised vectors) or 'l2'
    interaction = "colbert"  # 'colbert' (sum of all maxima) or 'flipr' (sum of the top-k maxima)
    query_maxlen = None      # flipr: number of "original" query tokens (None = all of them);
                             # the original code requires 64 and treats the rest as expansion tokens
    flipr_k2 = 8             # flipr: top-k over the query tokens beyond query_maxlen
    pad_value = -9999.0      # value given to padding before the max (as in the original)


def colbert_score_reduce(scores_padded, D_mask):
    """Original colbert_score_reduce: scores_padded (C, L, n), D_mask (C, L) -> (C,)."""
    # Riduce la matrice delle similarità token-token a un punteggio per candidato.
    # I token di padding ricevono un valore molto basso (-9999), così non vincono mai il massimo
    scores_padded = np.where(D_mask[:, :, None], scores_padded, Config.pad_value)
    # "Max" di MaxSim: per ogni token della query, il token del documento più simile
    scores = scores_padded.max(axis=1)                       # (C, n) best document token per query token

    if Config.interaction == "flipr":
        # Variante FLIPR (non usata di default): invece di sommare i massimi di TUTTI i token
        # della query, somma solo i migliori. I token "originali" della query (i primi
        # query_maxlen) contribuiscono con la metà migliore (k1); gli eventuali token di
        # espansione (quelli oltre query_maxlen) con i loro flipr_k2 migliori
        qlen = scores.shape[1] if Config.query_maxlen is None else min(Config.query_maxlen, scores.shape[1])
        k1 = max(1, qlen // 2)
        A = -np.sort(-scores[:, :qlen], axis=1)[:, :k1].sum(axis=1)   # top-K1 maxima of the original tokens
        B = 0.0
        if Config.flipr_k2 <= scores.shape[1] - qlen:
            B = -np.sort(-scores[:, qlen:], axis=1)[:, :Config.flipr_k2].sum(axis=1)
        return A + B

    # Interazione standard di ColBERT: somma dei massimi su tutti i token della query
    return scores.sum(axis=1)


def colbert_score(Q, D_padded, D_mask):
    """Original colbert_score: Q (n, dim), D_padded (C, L, dim), D_mask (C, L) -> (C,)."""
    # Similarità coseno tra ogni token dei documenti e ogni token della query (i vettori sono
    # normalizzati, quindi il prodotto scalare è il coseno). Nota: l'ordine degli assi è
    # (C, L, n), cioè trasposto rispetto a initial_program.py, come nel codice originale
    scores = D_padded @ Q.T                                   # (C, L, n) = D_padded @ Q^T
    return colbert_score_reduce(scores, D_mask)


def score(Q, D_padded, D_mask):
    """Original ColBERT.score: chooses the similarity."""
    # Punto di ingresso dello scoring: sceglie la misura di similarità tra token
    if Config.similarity == "l2":
        # Variante L2 (non usata di default): al posto del coseno usa la distanza euclidea
        # al quadrato, cambiata di segno (più vicino = punteggio più alto)
        # original: -((Q - D)^2).sum(-1), max over document tokens, sum over query tokens;
        # computed as -(|q|^2 + |d|^2 - 2 q.d) to avoid a (C, n, L, dim) array
        qq = (Q * Q).sum(axis=1)                               # (n,) norme al quadrato dei token query
        dd = (D_padded * D_padded).sum(axis=2)                 # (C, L) norme al quadrato dei token documento
        neg_dist = -(qq[None, None, :] + dd[:, :, None] - 2.0 * (D_padded @ Q.T))   # (C, L, n)
        neg_dist = np.where(D_mask[:, :, None], neg_dist, -np.inf)  # padding never wins
        return neg_dist.max(axis=1).sum(axis=1)                # MaxSim con la distanza L2
    # Caso di default: coseno + interazione ColBERT
    return colbert_score(Q, D_padded, D_mask)


# EVOLVE-BLOCK-END


def rerank(q_tok, q_glob, c_tok, c_mask, c_glob, s0):
    # q_glob, c_glob and s0 are passed by the evaluator but not used: only the ColBERT score counts
    # Funzione chiamata dall'evaluator, fuori dal blocco evolutivo: riceve tutti gli input
    # (perché l'interfaccia è la stessa per tutti i programmi) ma usa solo i token.
    # Nei run con questo seed, però, Opus ha recuperato i vettori globali riscrivendo rerank
    # o leggendoli dallo stack delle chiamate: per questo è stato creato l'evaluator solo-locale
    return score(q_tok, c_tok, c_mask)
