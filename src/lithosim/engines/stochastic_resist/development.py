"""Development: from the protected fraction to a cleared / remaining resist map.

Two models, both positive tone (exposed, deprotected resist dissolves):

* **Threshold** (baseline): the resist clears where the depth-averaged protected
  fraction falls below ``m_th``.
* **Mack rate model** with vertical development: the dissolution rate is

      r(m) = r_max (a + 1)(1 - m)^n / (a + (1 - m)^n) + r_min,
      a = (n + 1) / (n - 1) (1 - m_th)^n,

  and the front moves straight down, so the time to clear a column is
  ``T(x, y) = sum_k dz / r(m_k)``. A column is open after a development time
  ``t_dev`` when ``T <= t_dev``. Lateral development (undercut) is neglected:
  this is the vertical limit of the level-set front ``phi_t + r |grad phi| = 0``.

Both return a continuous map ``phi`` whose zero level set is the printed edge
(``phi > 0`` cleared), so edges can be located to sub-pixel accuracy.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Developer:
    model: str = "mack"  # or "threshold"
    m_th: float = 0.5
    r_max: float = 100e-9  # [m/s]
    r_min: float = 0.05e-9  # [m/s]
    n: float = 10.0
    time: float = 30.0  # [s]

    @property
    def a(self) -> float:
        return (self.n + 1) / (self.n - 1) * (1 - self.m_th) ** self.n

    def rate(self, m: np.ndarray) -> np.ndarray:
        u = (1 - np.clip(m, 0.0, 1.0)) ** self.n
        return self.r_max * (self.a + 1) * u / (self.a + u) + self.r_min


def develop(m: np.ndarray, dz: float, dev: Developer) -> np.ndarray:
    """``phi`` (ny, nx): positive where the column clears, zero on the printed edge."""
    if dev.model == "threshold":
        return dev.m_th - np.asarray(m).mean(axis=0)
    if dev.model == "mack":
        T = (dz / dev.rate(m)).sum(axis=0)
        return np.log(dev.time / T)
    raise ValueError("developer model must be 'mack' or 'threshold'")


def clear_time(m: np.ndarray, dz: float, dev: Developer) -> np.ndarray:
    """Time to develop through the film, ``T = sum dz / r(m)`` [s]."""
    return (dz / dev.rate(m)).sum(axis=0)


__all__ = ["Developer", "develop", "clear_time"]
