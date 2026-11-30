"""Tail activity of a state (Note S2): volume average over the tail of f s k1(T), relative to k1 at 627 C."""
import numpy as np

R = 8.314462618


def tail_activity(state, z0, f=1.0, E=240.1e3):
    env = state.environment
    T = np.asarray(env['T_K'])                       # (nx, nr, shells)
    sw = np.asarray(env['shell_weights']); rw = np.asarray(env['annular_weights'])
    s = np.asarray(state.health)
    nx = T.shape[0]; L = state.conditions['length_m']
    zc = (np.arange(nx) + .5) * L / nx
    k = np.exp(-E / (R * T)) / np.exp(-E / (R * (627 + 273.15)))
    kc = np.sum(k * sw[None, None, :], axis=2)       # pellet mean of k1, per cell
    m = zc >= z0 - 1e-9
    return float(f * np.sum((s * kc)[m] * rw[None, :]) / (m.sum() * rw.sum()))


def lam_from_activity(a):
    """Decay length of Fig. 3e: 0.0639 m x a^-0.369."""
    return 0.0639 * a ** -0.369
