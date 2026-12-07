"""Scan-integrated exposure: what one point of the wafer receives while it crosses
the slit.

During its exposure time a point sees the aerial image displaced by the image motion
of the two stages ``(e_x, e_y)``, defocused by ``e_z`` and scaled by the energy of the
pulses that arrive. With slit weights ``w_j`` (unit sum) and relative pulse energy
``a_j`` per stage sample the exposure, relative to the nominal clear-field dose, is

    E(x) = sum_j w_j a_j I(x - e_j; z_j).

``I`` is periodic, so the shift is a phase ramp in its Fourier transform, and the
focus dependence is taken from the focus stack by linear interpolation between planes:

    E^(k) = sum_m I^_m(k) sum_j w_j a_j c_jm exp(-i k . e_j).

Nothing is approximated in the motion: no Gaussian blur, no moving-average shift.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .engines.euv_stage.exposure import slit_window


@dataclass
class Window:
    """Samples of one point's exposure."""

    index: np.ndarray  # indices into the stage record
    weight: np.ndarray  # slit weights, unit sum
    ex: np.ndarray  # image displacement relative to the wafer [m]
    ey: np.ndarray
    ez: np.ndarray  # focus error [m]
    energy: np.ndarray  # relative pulse energy per sample (1 = nominal)
    time: np.ndarray

    @property
    def ma(self) -> np.ndarray:
        """Moving average of (x, y, z)."""
        return np.array([self.weight @ e for e in (self.ex, self.ey, self.ez)])

    @property
    def msd(self) -> np.ndarray:
        m = self.ma
        return np.sqrt(
            np.maximum(
                [
                    self.weight @ (e - mi) ** 2
                    for e, mi in zip((self.ex, self.ey, self.ez), m, strict=True)
                ],
                0.0,
            )
        )

    @property
    def dose_error(self) -> float:
        """Relative error of the delivered dose."""
        return float(self.weight @ self.energy - 1.0)


def bin_pulses(t_pulse, e_pulse, t0: float, dt: float, n: int) -> np.ndarray:
    """Mean relative energy of the pulses falling in each of ``n`` stage samples
    ``[t0 + j dt, t0 + (j + 1) dt)``. A sample without a pulse gets 0 energy, so the
    result is scaled to the pulses per sample of the nominal rate."""
    t_pulse, e_pulse = np.asarray(t_pulse, float), np.asarray(e_pulse, float)
    j = np.floor((t_pulse - t0) / dt).astype(int)
    ok = (j >= 0) & (j < n)
    tot = np.bincount(j[ok], weights=e_pulse[ok], minlength=n)
    per_sample = ok.sum() / n if ok.any() else 1.0
    return tot / per_sample


def window(motion, centre: int, shape: str = "tophat", energy: np.ndarray | None = None) -> Window:
    """The exposure window centred on sample ``centre`` of an ``ImageMotion``."""
    dt = float(motion.time[1] - motion.time[0])
    w = slit_window(motion.exposure_time, dt, shape)
    h = w.size // 2
    if centre - h < 0 or centre + h >= motion.time.size:
        raise ValueError("the exposure window does not fit inside the stage record")
    idx = np.arange(centre - h, centre + h + 1)
    a = np.ones(w.size) if energy is None else np.asarray(energy, float)
    if a.shape != w.shape:
        raise ValueError("energy must have one value per window sample")
    return Window(idx, w, motion.dx[idx], motion.dy[idx], motion.dz[idx], a, motion.time[idx])


def still(n: int = 1) -> Window:
    """The window of a machine that does not move and a source that does not flicker."""
    z = np.zeros(n)
    return Window(np.arange(n), np.full(n, 1.0 / n), z, z, z, np.ones(n), z)


def focus_weights(z, planes) -> tuple[np.ndarray, int]:
    """Linear interpolation weights ``c`` (len(z), len(planes)) and the number of
    samples outside the stack (clamped to its ends)."""
    z, planes = np.asarray(z, float), np.asarray(planes, float)
    if planes.size == 1:
        return np.ones((z.size, 1)), 0
    outside = int(np.sum((z < planes[0]) | (z > planes[-1])))
    zc = np.clip(z, planes[0], planes[-1])
    i = np.clip(np.searchsorted(planes, zc) - 1, 0, planes.size - 2)
    f = (zc - planes[i]) / (planes[i + 1] - planes[i])
    c = np.zeros((z.size, planes.size))
    c[np.arange(z.size), i] = 1 - f
    c[np.arange(z.size), i + 1] = f
    return c, outside


def integrate(stack, planes, pixel: float, win: Window, focus_offset: float = 0.0):
    """Relative exposure map ``(ny, nx)`` and the number of samples whose focus lay
    outside the stack. ``planes`` are the absolute focus values of ``stack``;
    ``focus_offset`` is added to the stage focus error (planes already include the
    machine's focus setting, so this is for extra, wafer-level offsets)."""
    stack = np.asarray(stack, float)
    if stack.ndim == 2:
        stack = stack[None]
    nz, ny, nx = stack.shape
    c, outside = focus_weights(np.asarray(planes)[nz // 2] + win.ez + focus_offset, planes)
    kx = 2 * np.pi * np.fft.rfftfreq(nx, pixel)
    ky = 2 * np.pi * np.fft.fftfreq(ny, pixel)
    wa = win.weight * win.energy
    out = np.zeros((ny, nx // 2 + 1), complex)
    px = np.exp(-1j * np.outer(win.ex, kx))  # (n, nkx)
    py = np.exp(-1j * np.outer(win.ey, ky))  # (n, nky)
    for m in range(nz):
        g = wa * c[:, m]
        if not np.any(g):
            continue
        # sum_j g_j exp(-i ky ey_j) exp(-i kx ex_j), as a matrix product
        H = (py * g[:, None]).T @ px
        out += np.fft.rfft2(stack[m]) * H
    return np.fft.irfft2(out, s=(ny, nx)), outside
