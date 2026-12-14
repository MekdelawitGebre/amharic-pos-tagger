"""Task 3: Viterbi decoding from scratch in log space. Time O(n*|T|^2), memory O(n*|T|)."""
import numpy as np


def initialisation(logpi, logB, first_obs, n):
    """V_1(t) = log pi(t) + log B(t, w1)"""
    T = len(logpi)
    V = np.full((n, T), -np.inf)
    bp = np.zeros((n, T), dtype=int)
    V[0] = logpi + logB[:, first_obs]
    return V, bp


def recursion(V, bp, logA, logB, obs):
    """V_i(t) = max_t' [V_{i-1}(t') + log A(t'->t)] + log B(t, w_i); keep argmax as backpointer."""
    for i in range(1, len(obs)):
        scores = V[i - 1][:, None] + logA            # rows: previous tag t', columns: tag t
        bp[i] = scores.argmax(axis=0)
        V[i] = scores.max(axis=0) + logB[:, obs[i]]
    return V, bp


def termination(V):
    """t_n* = argmax_t V_n(t)"""
    last = int(V[-1].argmax())
    return last, float(V[-1, last])


def backtracking(bp, last):
    """t_{i-1}* = bp_i(t_i*)"""
    path = [last]
    for i in range(len(bp) - 1, 0, -1):
        path.append(int(bp[i, path[-1]]))
    return path[::-1]


def viterbi(model, words):
    """Return (tags, best log probability, V matrix, backpointers)."""
    if not words:
        return [], 0.0, None, None
    obs = [model.encode(w) for w in words]
    V, bp = initialisation(model.logpi, model.logB, obs[0], len(obs))
    V, bp = recursion(V, bp, model.logA, model.logB, obs)
    last, score = termination(V)
    path = backtracking(bp, last)
    return [model.tags[j] for j in path], score, V, bp


def tag(model, words):
    return viterbi(model, words)[0]
