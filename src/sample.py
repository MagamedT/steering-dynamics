"""Sampling texts token by token. Only the token counts are kept, since the models depend on the text through them."""
import numpy as np
import torch


def sample_toy(pi, s, N, n_max, rng):
    """Frequencies S_n [n_max - N + 1, V], n = N, ..., n_max, of one text sampled after a prompt of N tokens with frequencies s.

    In a toy model every row of the kernel is pi(s), so x_{n+1} ~ pi(S_n), and S_{n+1} = S_n + (e_{x_{n+1}} - S_n) / (n + 1).
    """
    V = len(s)
    path = [s]
    for n in range(N, n_max):
        x = (rng.random() > pi(s).cumsum()[:-1]).sum()        # inverse-CDF draw of the next token
        s = s + (np.eye(V)[x] - s) / (n + 1)
        path.append(s)
    return np.array(path)


def continue_texts(probs, counts, last, steps, generator):
    """Continues B texts at once by `steps` tokens, x_{n+1} ~ probs(counts, last).

    counts [B, V] and last [B] are updated in place. After each new token it yields (counts, last).
    The uniform numbers are drawn on the CPU in single precision, so that the seed fixes them on every device.
    """
    rows = torch.arange(len(counts), device=counts.device)
    for _ in range(steps):
        cdf = probs(counts, last).cumsum(1)
        uniform = torch.rand(len(counts), 1, generator=generator, dtype=torch.float32).to(counts.device)
        last = (uniform > cdf[:, :-1]).sum(1)                   # inverse-CDF draw of the next token
        counts[rows, last] += 1
        yield counts, last
