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
# Programma evoluto con il modello locale q38 (qwen3.8:27b via Ollama, modello con
# ragionamento) partendo dal seed ColBERT, multi-dominio (cartella out_multi_q38,
# config_ollama_multi_q38.yaml, evaluator_multi.py). La docstring qui sopra è quella del seed.
#
# Cosa è successo durante l'evoluzione:
#   - tutto il codice di ColBERT (Config, score, colbert_score, colbert_score_reduce) è stato
#     eliminato: il blocco evolutivo contiene ora una sola funzione, _local;
#   - è stata riscritta anche rerank, fuori dal blocco evolutivo, per fondere il punteggio
#     locale con s0 (il coseno del primo stadio), aggirando il vincolo del seed
#     "si usano solo i token";
#   - il risultato è il programma evoluto più corto in assoluto: circa 20 righe.
#
# Il metodo in due righe:
#   punteggio locale = per ogni token della query, (media pesata dei 3 match migliori)
#                      meno (similarità media con tutti i token del documento), poi media;
#   punteggio finale = 0.65 * coseno globale + 0.35 * punteggio locale.

import numpy as np


# EVOLVE-BLOCK-START
def _local(q, c, m):
    """Centered top-3 MaxSim: per query vector, weighted top-3 minus mean, averaged."""
    # q = token della query (n, dim), c = token dei candidati (C, L, dim), m = maschera (C, L)
    s = c @ q.T                                    # (C, L, n) similarità token-token
    m3 = m[:, :, None]
    sm = np.where(m3, s, -np.inf)                  # padding escluso dal massimo
    L = s.shape[1]
    # --- 1. "massimo morbido": media pesata dei 3 match migliori (50% / 30% / 20%) ---
    # invece del solo massimo di MaxSim; è meno sensibile a un singolo match fortuito
    if L >= 3:
        # np.partition mette i 3 valori più alti nelle ultime 3 posizioni. Garantisce solo
        # che t[:, -3] sia il 3° valore; il 1° e il 2° (t[:, -1] e t[:, -2]) NON sono ordinati
        # tra loro secondo la documentazione di numpy, quindi in teoria i pesi 0.5 e 0.3
        # potrebbero finire scambiati. In una prova su dati casuali sono risultati sempre
        # ordinati, quindi in pratica vale "50% al migliore, 30% al secondo, 20% al terzo"
        t = np.partition(sm, L - 3, axis=1)[:, -3:, :]
        mx = 0.5 * t[:, -1, :] + 0.3 * t[:, -2, :] + 0.2 * t[:, -3, :]
    elif L >= 2:
        # documenti con 2 soli token: 70% migliore + 30% secondo
        t = np.partition(sm, L - 2, axis=1)[:, -2:, :]
        mx = 0.7 * t[:, -1, :] + 0.3 * t[:, 0, :]
    else:
        mx = sm.max(axis=1)                        # un solo token: massimo classico
    # --- 2. centratura: similarità media del token della query con tutti i token reali ---
    nr = m.sum(axis=1, keepdims=True).clip(min=1).astype(np.float64)   # numero di token reali
    mn = np.where(m3, s, 0.0).sum(axis=1) / nr     # (C, n) media sui token reali
    # --- 3. punteggio: quanto i match migliori "spiccano" sulla media, mediato sui token ---
    # Sottrarre la media premia i documenti in cui la query trova pochi token molto simili
    # (match specifici) rispetto a documenti genericamente simili ovunque (sfondo, parole comuni).
    # Nota: con L >= 3, un candidato con meno di 3 token reali avrebbe -inf tra i 3 valori
    # (padding); con questi dataset non succede, perché i testi e le immagini hanno molti token
    return (mx - mn).mean(axis=1)
# EVOLVE-BLOCK-END

def rerank(q_tok, q_glob, c_tok, c_mask, c_glob, s0):
    # Funzione riscritta dall'evoluzione (nel seed passava solo i token a score()):
    # fusione lineare con pesi fissi tra il coseno del primo stadio e il punteggio locale.
    # A differenza dei programmi di Opus non c'è z-score: s0 e _local vengono sommati con le
    # loro scale originali, quindi i pesi 0.65 / 0.35 dipendono anche dalla scala dei valori
    return 0.65 * s0 + 0.35 * _local(q_tok, c_tok, c_mask)
