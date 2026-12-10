"""The two kinds of models of the paper.

ToyModel  one layer with uniform attention on V = 3 tokens. Every row of the next-token kernel is the same,
          so the stationary law pi_alpha(s) is this row and is explicit.
GPT       one block of a GPT-like transformer (no positional encoding, no normalisation), trained on a synthetic
          corpus. CountForm rewrites it as a function of the token counts, which is what the ODE needs.
"""
import math

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

torch.set_default_dtype(torch.float64)   # the ODE is computed in double precision
torch.set_grad_enabled(False)            # nothing is trained here


# ---------------------------------------------------------------- toy model, V = 3

def softmax(z):
    e = np.exp(z - z.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


class ToyModel:
    """pi_alpha(s) = softmax(M s + alpha beta), or softmax(LN(M s + alpha beta)) with a final LayerNorm.

    M s is the attention output of the text with token frequencies s (uniform attention), beta the steering direction.
    Every function takes one point s [V] or one point per row [B, V].
    """

    def __init__(self, M, beta, layernorm=False, eps=1e-5):
        self.M, self.beta = np.asarray(M, float), np.asarray(beta, float)
        self.V = len(self.M)
        self.layernorm, self.eps = layernorm, eps     # LayerNorm with gain one and no bias, as in PyTorch
        self.P = np.eye(self.V) - 1 / self.V          # subtracts the mean of the coordinates

    def logits(self, s, alpha=0.0):
        x = s @ self.M.T + alpha * self.beta
        if self.layernorm:
            x = x @ self.P
            x = np.sqrt(self.V) * x / np.sqrt((x**2).sum(-1, keepdims=True) + self.eps * self.V)
        return x

    def pi(self, s, alpha=0.0):
        return softmax(self.logits(s, alpha))

    def jacobian(self, s, alpha=0.0):
        """Jacobian [V, V] of the field pi_alpha(s) - s at one point s."""
        p, D = self.pi(s, alpha), self.M              # D: Jacobian of the logits
        if self.layernorm:
            y = self.P @ (self.M @ s + alpha * self.beta)
            n = np.sqrt(y @ y + self.eps * self.V)
            D = np.sqrt(self.V) * (np.eye(self.V) / n - np.outer(y, y) / n**3) @ self.P @ self.M
        return (np.diag(p) - np.outer(p, p)) @ D - np.eye(self.V)


# ---------------------------------------------------------------- one-block GPT

D, D_MLP = 128, 512   # width of the residual stream and of the feed-forward block


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.q, self.k, self.v, self.o = (nn.Linear(D, D, bias=False) for _ in range(4))
        self.fc1, self.fc2 = nn.Linear(D, D_MLP), nn.Linear(D_MLP, D)

    def feed_forward(self, x):
        return x + self.fc2(F.gelu(self.fc1(x), approximate="tanh"))

    def forward(self, x):
        length = x.shape[1]
        score = self.q(x) @ self.k(x).transpose(1, 2) / math.sqrt(D)
        score = score.masked_fill(torch.triu(torch.ones(length, length, dtype=torch.bool, device=x.device), 1), float("-inf"))   # causal mask
        return self.feed_forward(x + self.o(score.softmax(-1) @ self.v(x)))


class GPT(nn.Module):
    """Causal transformer without positional encoding and without normalisation: tokens [batch, length] -> logits [batch, length, V]."""

    def __init__(self, V):
        super().__init__()
        self.emb = nn.Embedding(V, D)
        nn.init.normal_(self.emb.weight, std=0.5)
        self.blocks, self.unembed = nn.ModuleList([Block()]), nn.Linear(D, V)

    def residual(self, tokens):
        """Last residual stream [batch, length, D], the input of the unembedding."""
        x = self.emb(tokens)
        for block in self.blocks:
            x = block(x)
        return x

    def forward(self, tokens):
        return self.unembed(self.residual(tokens))


class CountForm:
    """The GPT as a function of the token counts.

    Without positional encoding all the positions holding the token c have the same key and value, so for the last
    token a the attention output is h_a(s) = sum_c s_c e^{sigma_ac} v_c / sum_c s_c e^{sigma_ac}. It depends on the
    text only through its counts s (or its frequencies, the formula is unchanged by rescaling s).
    """

    def __init__(self, model):
        block = model.blocks[0]
        self.block, self.unembed, self.keys = block, model.unembed, model.emb.weight
        self.weight = (block.q(self.keys) @ block.k(self.keys).T / math.sqrt(D)).exp()   # weight[a, c] = exp(sigma_ac)
        self.value = block.o(block.v(self.keys))                                         # value[c] = v_c
        self.V = len(self.keys)

    def residual(self, counts, last):
        """Last residual stream [B, D] for texts with these counts [B, V] and this last token [B]."""
        attention = counts * self.weight[last]
        return self.block.feed_forward(self.keys[last] + attention / attention.sum(1, keepdim=True) @ self.value)

    def probs(self, counts, last, tilt=0.0):
        """Next-token distributions [B, V]. Steering adds the tilt alpha beta to the logits."""
        return (self.unembed(self.residual(counts, last)) + tilt).softmax(-1)

    def kernel(self, S, tilt=0.0):
        """Kernels K_s [B, V, V] at the frequencies S [B, V]: row a is the next-token law after the token a."""
        B, V = len(S), self.V
        logits = self.unembed(self.residual(S.repeat_interleave(V, 0), torch.arange(V).repeat(B))).view(B, V, V)
        return (logits + tilt).softmax(-1)


def steering_vector(model, sentences, mask, ids):
    """Steering vector of a concept: mean over the sentences with a token of `ids`, minus mean over as many without.

    Each sentence is one prompt, represented by the mean over its tokens of the residual stream.
    mask   1 on the tokens of a sentence, 0 on its padding: it keeps the padding out of this mean.
    ids    the token ids of the concept: a sentence with one of them goes to the first group, the others to the second.
    """
    hidden = (model.residual(sentences) * mask[..., None]).sum(1) / mask.sum(1, keepdim=True)   # h_j, mean over the positions
    has = torch.isin(sentences, ids).any(1)
    size = int(min(has.sum(), (~has).sum()))
    return hidden[has][:size].mean(0) - hidden[~has][:size].mean(0)
