"""the trained GPT and its corpus, the judge answers, and the cache of the long computations."""
import copy
import json
from pathlib import Path

import torch

from model import GPT

ROOT = Path(__file__).parent.parent   # the repository, one level above src/
DATA, RESULTS, FIGURES = ROOT / "data", ROOT / "results", ROOT / "figures"
DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"   # for sampling


def load_gpt():
    """The trained one-block GPT in double precision, and its corpus.

    corpus["vocab"]        the V = 55 tokens: the fifty words of Green Eggs and Ham, punctuation and the end of story EOS
    corpus["topics"]       the nouns of the four topics of the stories
    corpus["train"]        the first 256 000 tokens of the training text
    corpus["heldout"]      the first 29 held-out stories, one after the other (6409 tokens)
    corpus["starts"]       the first 120 tokens of every held-out story of at least 121 tokens, and corpus["start_topic"] its topic
    """
    corpus = torch.load(DATA / "gpt_topics.pt")
    model = GPT(len(corpus["vocab"]))
    model.load_state_dict(corpus.pop("state_dict"))
    return model.double().eval(), corpus


def fast_copy(model):
    """Single-precision copy of the model on DEVICE, for sampling."""
    return copy.deepcopy(model).float().to(DEVICE)


def counts_of(tokens, V):
    return torch.bincount(tokens, minlength=V).double()


def sentences(tokens, vocab):
    """Cuts a text into its sentences, to give them to the model as one batch.

    A sentence ends with . ? or ! and the end-of-story token EOS is dropped.
    Returns two tables with one row per sentence (J sentences, L the length of the longest one):
      tokens [J, L]   the token ids of the sentence, then zeros (padding)
      mask   [J, L]   1 on the tokens of the sentence, 0 on the padding
    Only used for the building of the steering vector.
    """
    stops = torch.isin(tokens, torch.tensor([vocab.index(t) for t in (".", "?", "!", "EOS")])).nonzero()[:, 0] + 1
    spans = [s for s in torch.tensor_split(tokens, stops.tolist()) if len(s) > 1 and s[-1] != vocab.index("EOS")]
    padded = torch.zeros(len(spans), max(len(s) for s in spans), dtype=torch.long)
    mask = torch.zeros(padded.shape)
    for j, s in enumerate(spans):
        padded[j, :len(s)] = s
        mask[j, :len(s)] = 1
    return padded, mask


def load_judge():
    """Texts read by the judge LLM, its answers, and the prompts it received."""
    return json.load(open(DATA / "judge_shelters.json"))


def cached(name, compute, **params):
    """caching function for compute(), stored in results/<name>.pt with the parameters which produced it. Computed again when they change."""
    path = RESULTS / f"{name}.pt"
    if path.exists():
        stored = torch.load(path)
        if stored["params"] == params:
            return stored["results"]
    results = compute()
    torch.save({"params": params, "results": results}, path)
    return results
