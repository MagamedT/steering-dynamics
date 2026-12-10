# steering-dynamics

This repository contains the code for the paper [Activation Steering and the Dynamics of Language Model Sampling](https://arxiv.org/abs/2612.15310) (Taimeskhanov, Garreau, 2026).

| folder | content |
|---|---|
| `src/` | the synthetic corpus, the models (toy model with three tokens, one-block GPT), the ODE and its equilibria, the samplers, data loading and caching, the figure style |
| `data/` | the trained GPT with its corpus |
| `results/` | caches of the long computations |

```bash
pip install -r requirements.txt
```
