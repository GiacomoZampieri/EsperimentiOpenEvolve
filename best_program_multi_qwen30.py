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
# Programma evoluto con il modello locale qwen3-coder:30b (via Ollama) partendo dal seed
# ColBERT, multi-dominio, 30 iterazioni (cartella out_multi_qwen, config_ollama_multi.yaml,
# evaluator_multi.py). Il migliore è stato trovato all'iterazione 11 (dev 1.005) e non è più
# cambiato fino alla 30. La docstring qui sopra è quella del seed.
#
# Cosa è successo durante l'evoluzione:
#   - il blocco evolutivo è rimasto IDENTICO al seed: il MaxSim di ColBERT non è stato toccato;
#   - l'unica modifica è in rerank, che sta FUORI dal blocco evolutivo: qwen l'ha riscritta
#     per moltiplicare il punteggio MaxSim per un peso che dipende dal coseno globale.
#     Anche qui, quindi, il vincolo del seed ("si usano solo i token") è stato aggirato.
#
# Il metodo in una riga:
#   punteggio = MaxSim(ColBERT) x peso,  peso = funzione lineare del coseno globale
#   (circa 0.29 per coseno 0, 1.0 per coseno 1).
# I commenti in inglese sono quelli del file (seed o qwen); quelli in italiano sono aggiunti dopo.
# Alcuni commenti di qwen non descrivono correttamente il codice: sono segnalati sotto.

import numpy as np


# EVOLVE-BLOCK-START
# (blocco invariato rispetto al seed ColBERT)
class Config:
    # options of the original ColBERTConfig used by the scoring code
    similarity = "cosine"    # 'cosine' (dot product of normalised vectors) or 'l2'
    interaction = "colbert"  # 'colbert' (sum of all maxima) or 'flipr' (sum of the top-k maxima)
    query_maxlen = None      # flipr: number of "original" query tokens (None = all of them);
                             # the original code requires 64 and treats the rest as expansion tokens
    flipr_k2 = 8             # flipr: top-k over the query tokens beyond query_maxlen
    pad_value = -9999.0      # value given to padding before the max (as in the original)


def colbert_score_reduce(scores_padded, D_mask):
    """Original colbert_score_reduce: scores_padded (C, L, n), D_mask (C, L) -> (C,)."""
    # padding a -9999, massimo per token della query, somma sui token (MaxSim)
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


def score(Q, D_padded, D_mask):
    """Original ColBERT.score: chooses the similarity."""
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
    # Funzione riscritta da qwen (nel seed passava solo i token a score())

    # --- 1. punteggio locale: MaxSim originale di ColBERT ---
    # Use the base colbert score as the core signal
    base_score = score(q_tok, c_tok, c_mask)

    # --- 2. coseno globale tra query e candidati ---
    # (coincide con s0, che contiene già lo stesso coseno: qui viene ricalcolato)
    # Compute global similarity
    global_scores = np.sum(q_glob * c_glob, axis=1)  # (C,)

    # coseni negativi portati a 0 (il coseno è già <= 1, quindi il limite superiore non agisce)
    # Normalize global scores to [0, 1] range
    global_scores = np.clip(global_scores, 0, 1)

    # CODICE MORTO: s0_norm viene calcolato ma non è mai usato nel seguito
    # Use the first-stage cosine score as a baseline for normalization
    # This helps balance the scales between text and image domains
    s0_norm = np.clip(s0 / (np.mean(s0) + 1e-8), 0, 1)

    # Simple adaptive weighting that works well across both domains:
    # - For high global scores, we boost the base score slightly
    # - For low global scores, we reduce the base score significantly
    # - But we also consider the first-stage score to avoid overfitting to global similarity
    # (Questi commenti di qwen sono imprecisi: il peso non supera mai 1, quindi non c'è
    #  nessun "boost"; e il punteggio del primo stadio s0 non viene usato)

    # --- 3. peso in funzione del coseno globale ---
    # Nonostante il commento, la funzione è LINEARE, non una sigmoide:
    #   coseno 0   -> 0.5 + 0.5 * (-0.3 / 0.7) ~ 0.29
    #   coseno 0.3 -> 0.5
    #   coseno 1   -> 1.0
    # Use a sigmoid-like function for smoother transition
    weight_global = 0.5 + 0.5 * (global_scores - 0.3) / (0.7 + 1e-8)
    # dato che il coseno è tra 0 e 1, il peso è già tra 0.29 e 1.0: questo clip non ha effetto
    weight_global = np.clip(weight_global, 0.2, 1.5)

    # --- 4. fusione moltiplicativa: MaxSim x peso ---
    # A differenza dei programmi di Opus (somma di z-score), qui i due segnali si moltiplicano:
    # un candidato con coseno globale basso vede il suo MaxSim ridotto fino a circa il 29%
    # Combine local and global signals with a balanced approach
    combined_score = base_score * weight_global

    # (nessuna normalizzazione viene effettivamente applicata, nonostante il commento)
    # Apply final normalization to prevent extreme values
    return combined_score
