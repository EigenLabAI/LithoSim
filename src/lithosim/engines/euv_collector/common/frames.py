"""Coordinate frames and rigid transforms (homogeneous 4 x 4 matrices).

Every geometric dataset names its frame. The machine uses a small tree:

* ``machine``  - fixed scanner frame, z along the optical axis of the source module.
* ``source``   - origin at the plasma (collector first focus).
* ``if``       - origin at the intermediate focus, z along the beam leaving the collector.
* ``mask``, ``wafer``, ``viewer`` - added by the later engines.

A :class:`Transform` maps points from its ``src`` frame into its ``dst`` frame;
composition checks that the frames chain, so a vector in the wrong frame is an
error, not a silent misplacement.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def rotation(axis, angle: float) -> np.ndarray:
    """Rodrigues rotation matrix about a unit ``axis``."""
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K


@dataclass(frozen=True)
class Transform:
    """Rigid transform ``x_dst = R x_src + t``."""

    src: str
    dst: str
    R: np.ndarray
    t: np.ndarray

    @classmethod
    def identity(cls, src: str, dst: str) -> Transform:
        return cls(src, dst, np.eye(3), np.zeros(3))

    @classmethod
    def from_matrix(cls, src: str, dst: str, M: np.ndarray) -> Transform:
        return cls(src, dst, np.array(M[:3, :3], float), np.array(M[:3, 3], float))

    @property
    def matrix(self) -> np.ndarray:
        M = np.eye(4)
        M[:3, :3] = self.R
        M[:3, 3] = self.t
        return M

    def __post_init__(self) -> None:
        R = np.asarray(self.R, float)
        if R.shape != (3, 3) or not np.allclose(R.T @ R, np.eye(3), atol=1e-9):
            raise ValueError("R must be a rotation matrix")
        if abs(np.linalg.det(R) - 1) > 1e-9:
            raise ValueError("R must be proper (det = +1)")

    def points(self, p: np.ndarray) -> np.ndarray:
        return np.asarray(p, float) @ self.R.T + self.t

    def vectors(self, v: np.ndarray) -> np.ndarray:
        return np.asarray(v, float) @ self.R.T

    def inverse(self) -> Transform:
        return Transform(self.dst, self.src, self.R.T, -self.R.T @ self.t)

    def __matmul__(self, other: Transform) -> Transform:
        """``(self @ other)`` applies ``other`` first (other.dst must equal self.src)."""
        if other.dst != self.src:
            raise ValueError(f"cannot chain {other.src}->{other.dst} with {self.src}->{self.dst}")
        return Transform(other.src, self.dst, self.R @ other.R, self.R @ other.t + self.t)
