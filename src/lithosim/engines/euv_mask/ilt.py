"""Pixel-based inverse lithography with an adjoint gradient.

Unknowns: one real number ``theta`` per pixel; the absorber coverage is
``c = sigmoid(theta)`` and the normalised thin mask ``m = 1 + (rho - 1) c``. The image
``I`` of every process condition (an :class:`~euv_mask.imaging.Abbe2D` each, for
example nominal focus and two defocus planes) goes through a sigmoid resist,

``Z = sigmoid(a (I - t))``    (1 where the resist is exposed),

and the objective compares it with the target ``Z* = 1 - c*``:

``L = sum_k w_k mean((Z_k - Z*)^2) + mu_tv mean(sqrt(|grad c|^2 + eps^2))
       + mu_bin mean(4 c (1 - c))``.

The total-variation term discourages isolated pixels, the last term pushes the mask
towards binary. The gradient is analytic: with ``g = dL/dI``,

``dL/dc = 2 Re( conj(rho - 1) sum_s w_s F^{-1}[ conj(H_s) F[ g E_s ] ] )``,

so one gradient costs about two image evaluations. It is checked against central
finite differences in the validation suite.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from .imaging import Abbe2D


@dataclass(frozen=True)
class ILTOptions:
    resist_slope: float = 40.0  # a
    mu_tv: float = 0.02
    mu_bin: float = 0.02
    eps: float = 1e-3  # TV smoothing (coverage per pixel)
    iterations: int = 120
    theta0: float = 2.0  # initial |theta| inside / outside the target


@dataclass
class ILTResult:
    theta: np.ndarray
    coverage: np.ndarray  # continuous mask
    binary: np.ndarray  # thresholded at 0.5
    image: np.ndarray  # nominal image of the binary mask
    loss: float
    history: list[float] = field(default_factory=list)
    evaluations: int = 0


class Objective:
    def __init__(
        self,
        target_cov: np.ndarray,
        imagers: list[Abbe2D],
        rho: complex,
        threshold: float,
        weights=None,
        options: ILTOptions | None = None,
    ):
        self.target = 1.0 - np.asarray(target_cov, float)  # exposed where no absorber
        self.imagers, self.rho, self.thr = imagers, rho, threshold
        w = np.ones(len(imagers)) if weights is None else np.asarray(weights, float)
        self.w = w / w.sum()
        self.opt = options or ILTOptions()

    def terms(self, c: np.ndarray) -> dict:
        o = self.opt
        m = 1 + (self.rho - 1) * c
        fid = 0.0
        for wk, im in zip(self.w, self.imagers, strict=True):
            Z = expit(o.resist_slope * (im.image(m) - self.thr))
            fid += wk * float(np.mean((Z - self.target) ** 2))
        gx = np.roll(c, -1, 1) - c
        gy = np.roll(c, -1, 0) - c
        tv = float(np.mean(np.sqrt(gx**2 + gy**2 + o.eps**2)))
        binar = float(np.mean(4 * c * (1 - c)))
        return {
            "fidelity": fid,
            "tv": tv,
            "binary": binar,
            "total": fid + o.mu_tv * tv + o.mu_bin * binar,
        }

    def value_and_grad(self, theta: np.ndarray) -> tuple[float, np.ndarray]:
        """Loss and ``dL/dtheta`` (same shape as ``theta``)."""
        o = self.opt
        c = expit(theta)
        m = 1 + (self.rho - 1) * c
        n = c.size
        loss = 0.0
        dc = np.zeros_like(c)
        for wk, im in zip(self.w, self.imagers, strict=True):
            I = im.image(m)
            Z = expit(o.resist_slope * (I - self.thr))
            loss += wk * float(np.mean((Z - self.target) ** 2))
            g = wk * 2 * (Z - self.target) * o.resist_slope * Z * (1 - Z) / n
            dc += 2 * np.real(np.conj(self.rho - 1) * im.adjoint(m, g))
        gx = np.roll(c, -1, 1) - c
        gy = np.roll(c, -1, 0) - c
        mag = np.sqrt(gx**2 + gy**2 + o.eps**2)
        loss += o.mu_tv * float(np.mean(mag))
        px, py = gx / mag, gy / mag
        dc += o.mu_tv * (np.roll(px, 1, 1) - px + np.roll(py, 1, 0) - py) / n
        loss += o.mu_bin * float(np.mean(4 * c * (1 - c)))
        dc += o.mu_bin * 4 * (1 - 2 * c) / n
        return loss, dc * c * (1 - c)


def optimize(
    target_cov: np.ndarray,
    imagers: list[Abbe2D],
    rho: complex,
    threshold: float,
    weights=None,
    options: ILTOptions | None = None,
    theta_init=None,
) -> ILTResult:
    """Minimise the objective with L-BFGS from the target itself (or ``theta_init``)."""
    options = options or ILTOptions()
    obj = Objective(target_cov, imagers, rho, threshold, weights, options)
    shape = np.asarray(target_cov).shape
    theta = (
        options.theta0 * (2 * np.asarray(target_cov, float) - 1)
        if theta_init is None
        else np.asarray(theta_init, float)
    )
    hist: list[float] = []
    count = [0]

    def fun(v):
        count[0] += 1
        f, g = obj.value_and_grad(v.reshape(shape))
        return f, g.ravel()

    res = minimize(
        fun,
        theta.ravel(),
        jac=True,
        method="L-BFGS-B",
        callback=lambda v: hist.append(fun(v)[0]),
        options={"maxiter": options.iterations, "maxcor": 12, "gtol": 1e-12, "ftol": 1e-13},
    )
    theta = res.x.reshape(shape)
    c = expit(theta)
    b = (c >= 0.5).astype(float)
    return ILTResult(
        theta, c, b, imagers[0].image(1 + (rho - 1) * b), float(res.fun), hist, count[0]
    )
