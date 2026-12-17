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
# Programma di partenza (seed) per OpenEvolve: re-ranking con MaxSim.
# Il re-ranking è diviso in quattro passi, ognuno in una funzione separata, così l'LLM
# può modificare una parte alla volta:
#   1. token_similarities: similarità tra ogni token della query e ogni token dei documenti
#   2. match:      per ogni token della query, quanto bene è "trovato" nel documento
#   3. aggregate:  come i valori dei singoli token diventano un unico punteggio per documento
#   4. combine:    come questo punteggio si combina con il segnale globale (coseno del primo stadio)
# Nel seed i passi 2-4 sono la versione più semplice possibile: MaxSim puro, senza usare i globali.

import numpy as np


# Solo il codice tra EVOLVE-BLOCK-START ed EVOLVE-BLOCK-END viene modificato dall'evoluzione;
# la funzione rerank, fuori dal blocco, resta fissa e chiama le quattro funzioni in ordine.
# EVOLVE-BLOCK-START
class Config:
    # EVOLVE: add parameters of your method here
    # Classe vuota in cui l'LLM può aggiungere i parametri (pesi, temperature, k...) del suo metodo
    pass


def token_similarities(q_tok, c_tok):
    """(n, dim) x (C, L, dim) -> (C, n, L) similarities between query and document tokens."""
    # einsum calcola tutti i prodotti scalari token-query x token-documento in una volta:
    # per ogni candidato c, token della query n e token del documento l -> sims[c, n, l].
    # I vettori sono normalizzati, quindi il prodotto scalare è la similarità coseno.
    return np.einsum("nd,cld->cnl", q_tok, c_tok)


def match(sims, c_mask):
    """EVOLVE: how each query token is matched in a document. (C, n, L) -> (C, n)."""
    # I token di padding (maschera False) valgono -inf, così non vengono mai scelti dal massimo
    sims = np.where(c_mask[:, None, :], sims, -np.inf)  # ignore padding
    # Per ogni token della query prende il token del documento più simile (il "Max" di MaxSim)
    return sims.max(axis=2)


def aggregate(best, q_tok):
    """EVOLVE: how the per-token matches are combined into one score. (C, n) -> (C,)."""
    # Somma i massimi su tutti i token della query (il "Sim" sommato di MaxSim):
    # tutti i token della query pesano allo stesso modo
    return best.sum(axis=1)


def combine(late, s0, q_glob, c_glob):
    """EVOLVE: how the late-interaction score is combined with the global/first-stage signal."""
    # Nel seed il punteggio finale è solo quello di MaxSim: s0, q_glob e c_glob sono ignorati.
    # L'evoluzione può usarli, ad esempio per fondere MaxSim con il coseno del primo stadio.
    return late
# EVOLVE-BLOCK-END


def rerank(q_tok, q_glob, c_tok, c_mask, c_glob, s0):
    # Funzione chiamata dall'evaluator per ogni query: esegue i quattro passi in sequenza
    sims = token_similarities(q_tok, c_tok)   # (C, n, L) similarità token-token
    best = match(sims, c_mask)                # (C, n) miglior match di ogni token della query
    late = aggregate(best, q_tok)             # (C,) punteggio di late interaction
    return combine(late, s0, q_glob, c_glob)  # (C,) punteggio finale per ordinare i candidati
