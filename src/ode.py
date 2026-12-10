"""The ODE ds/dt = pi(s) - s on the simplex: its field, its solutions and its equilibria."""
import numpy as np
import torch
from scipy.integrate import solve_ivp


def stationary(K):
    """Stationary laws [B, V] of the kernels K [B, V, V]: (I - K^T) pi = 0 and 1^T pi = 1, as one square system."""
    B, V = K.shape[:2]
    return torch.linalg.solve(torch.eye(V, dtype=K.dtype) - K.transpose(1, 2) + 1, torch.ones(B, V, 1, dtype=K.dtype))[..., 0]


# ---------------------------------------------------------------- solutions
# rk4: many solutions at once, one per row of s, on a fixed grid of times.
#      The rows are different starting points (Figures 3, 4) or different strengths (Figure 5).
# solve: one solution at any time t, to the tolerance 1e-10.
#      Figure 2 needs s_N(log(n / N)) at every n. 
# solve is faster than rk4 but rk4 works on batches.

def rk4_step(f, s, h):
    """One Runge-Kutta step of ds/dt = f(s). Works on numpy arrays and on torch tensors."""
    k1 = f(s); k2 = f(s + h / 2 * k1); k3 = f(s + h / 2 * k2); k4 = f(s + h * k3)
    return s + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


def rk4(f, s, T, steps):
    """Solution of ds/dt = f(s) from s, at the times 0, T / steps, ..., T: an array [steps + 1, ...]."""
    path = [s]
    for _ in range(steps):
        s = rk4_step(f, s, T / steps)
        path.append(s)
    return np.array(path)


def solve(f, s0, T):
    """Accurate solution of ds/dt = f(s) on [0, T] for a torch field f, as a function: times [m] -> s(t) [m, V]."""
    solution = solve_ivp(lambda t, s: f(torch.from_numpy(s)).numpy(), (0, T), s0.numpy(), rtol=1e-10, atol=1e-12, dense_output=True)
    return lambda t: torch.from_numpy(solution.sol(t.numpy()).T.copy())


# ---------------------------------------------------------------- equilibria of a toy model with three tokens

# Type of an equilibrium by its number u of unstable directions. With V = 3 the simplex has two directions, so u = 2 means
# that all are unstable. With more tokens, an equilibrium with 0 < u < V - 1 is a saddle and u = V - 1 an unstable point.
TYPE = {0: "attractor", 1: "saddle", 2: "unstable point"}


def tangent_basis(V):
    """Orthonormal basis [V - 1, V] of the plane 1^T z = 0, the directions of the simplex (which lies in the plane 1^T s = 1)."""
    return np.linalg.svd(np.ones((1, V)))[2][1:]


def restricted_jacobian(model, s, alpha=0.0):
    """Jacobian of pi_alpha - id restricted to the plane 1^T z = 0, a (V - 1) x (V - 1) matrix."""
    Qb = tangent_basis(model.V)
    return Qb @ model.jacobian(s, alpha) @ Qb.T


def unstable_dim(model, s, alpha=0.0):
    """Number u of eigenvalues of the Jacobian with positive real part. For V = 3: 0 attractor, 1 saddle, 2 unstable point."""
    return int((np.linalg.eigvals(restricted_jacobian(model, s, alpha)).real > 0).sum())


def newton(model, s, alpha=0.0, iterations=100):
    """Equilibrium near s found by Newton's method, or None."""
    Q = tangent_basis(model.V).T
    for _ in range(iterations):
        step = Q @ np.linalg.solve(restricted_jacobian(model, s, alpha), Q.T @ (model.pi(s, alpha) - s))
        s = s - step
        if np.abs(step).sum() < 1e-13:
            return s


def equilibria(model, alpha, starts, iterations=100):
    """Pairs (u, s), the distinct equilibria found by Newton's method from the rows of `starts`."""
    found = []
    for s in starts:
        s = newton(model, s, alpha, iterations)
        if s is not None and not any(np.abs(s - t).max() < 1e-6 for _, t in found):
            found.append((unstable_dim(model, s, alpha), s))
    return found


def simplex_grid(m, margin=0.0):
    """The points (i, j, m - i - j) / m of the simplex, shrunk so that every frequency is at least `margin`.
    margin used to not draw on the simplex edges.
    """
    return margin + (1 - 3 * margin) * np.array([[i, j, m - i - j] for i in range(m + 1) for j in range(m + 1 - i)]) / m


def bisect(test, lo, hi, steps=40):
    """the strength at which a binary test (yes/no) switches: Smallest alpha in [lo, hi] at which test(alpha) holds, if it fails at lo and holds at hi.
    Used for instance in Figure 6 to find the hopf/fold points.
    """
    for _ in range(steps):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if test(mid) else (mid, hi)
    return hi
