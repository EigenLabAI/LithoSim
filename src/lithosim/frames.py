"""Coordinate frames of the machine and the transforms between them.

Every dataset that crosses an engine boundary names its frame. The frames are

``machine``
    fixed. Origin at the image point on the wafer plane, z up (towards the
    projection optics), y the scan direction, x across the slit.
``source``
    origin at the plasma (first focus of the collector), z along the collector axis
    towards the intermediate focus (the collector engine's frame).
``if``
    origin at the intermediate focus, axes parallel to ``source``.
``mask``
    origin at the object point on the reticle, x and y in the patterned surface, z
    the outward normal of that surface (pointing down, towards the optics).
``wafer``
    origin at the image point, attached to the wafer: equal to ``machine`` when the
    stage is on its reference.
``viewer``
    right-handed, y up (the convention of the 3-D scene), metres.

A :class:`Transform` maps points from ``src`` to ``dst`` (``x_dst = R x_src + t``);
composition refuses frames that do not chain. The optical map from mask to wafer is
*not* a rigid transform: it demagnifies and inverts, and is kept apart as
:class:`ImageMap`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

FRAMES = ("machine", "source", "if", "mask", "wafer", "viewer")


def rotation(axis, angle: float) -> np.ndarray:
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K


def basis(z, x_hint=(0.0, 1.0, 0.0)) -> np.ndarray:
    """Right-handed rotation whose third column is ``z`` and whose first column is
    ``x_hint`` made orthogonal to it."""
    z = np.asarray(z, float) / np.linalg.norm(z)
    x = np.asarray(x_hint, float)
    x = x - (x @ z) * z
    x = x / np.linalg.norm(x)
    return np.column_stack([x, np.cross(z, x), z])


@dataclass(frozen=True)
class Transform:
    src: str
    dst: str
    R: np.ndarray
    t: np.ndarray

    def __post_init__(self) -> None:
        for f in (self.src, self.dst):
            if f not in FRAMES:
                raise ValueError(f"unknown frame {f!r}")
        R = np.asarray(self.R, float)
        if R.shape != (3, 3) or not np.allclose(R.T @ R, np.eye(3), atol=1e-9):
            raise ValueError("R must be a rotation matrix")
        if abs(np.linalg.det(R) - 1) > 1e-9:
            raise ValueError("R must be proper (det = +1)")

    @property
    def matrix(self) -> np.ndarray:
        M = np.eye(4)
        M[:3, :3] = self.R
        M[:3, 3] = self.t
        return M

    def point(self, p) -> np.ndarray:
        return np.asarray(p, float) @ np.asarray(self.R).T + self.t

    def vector(self, v) -> np.ndarray:
        return np.asarray(v, float) @ np.asarray(self.R).T

    def inverse(self) -> Transform:
        Rt = np.asarray(self.R).T
        return Transform(self.dst, self.src, Rt, -Rt @ self.t)

    def __matmul__(self, other: Transform) -> Transform:
        """``self @ other``: apply ``other`` first. Its ``dst`` must be our ``src``."""
        if other.dst != self.src:
            raise ValueError(f"cannot chain {other.src}->{other.dst} with {self.src}->{self.dst}")
        return Transform(other.src, self.dst, self.R @ other.R, self.R @ other.t + self.t)


@dataclass(frozen=True)
class ImageMap:
    """The projection from the mask surface to the wafer plane.

    A point ``(x, y)`` of the ``mask`` frame is imaged at
    ``(sign_x x / mag_x, sign_y y / mag_y)`` in the ``wafer`` frame, and a displacement
    of the reticle along its normal by ``dz`` moves the image along z by
    ``dz / (mag_x mag_y)``.
    """

    mag_x: float = 4.0
    mag_y: float = 4.0
    sign_x: float = -1.0
    sign_y: float = -1.0

    def to_wafer(self, xy) -> np.ndarray:
        xy = np.asarray(xy, float)
        return xy * np.array([self.sign_x / self.mag_x, self.sign_y / self.mag_y])

    def to_mask(self, xy) -> np.ndarray:
        xy = np.asarray(xy, float)
        return xy * np.array([self.sign_x * self.mag_x, self.sign_y * self.mag_y])

    @property
    def longitudinal(self) -> float:
        return 1.0 / (self.mag_x * self.mag_y)


def pixel_centres(n: int, pixel: float) -> np.ndarray:
    """Coordinates of the samples of a wafer tile: ``(j - n // 2) pixel``, the
    convention of the resist engine (sample ``n // 2`` sits on the origin)."""
    return (np.arange(n) - n // 2) * pixel


# ------------------------------------------------------------------ the machine
@dataclass(frozen=True)
class Layout:
    """Schematic placement of the modules, in the ``machine`` frame [m].

    Only the collector (from the collector engine's design) and the two stages (from
    the stage engine) are simulated geometry. The fold mirrors of the illuminator and
    of the projection optics are *schematic*: they are placed so that the chief ray
    obeys the law of reflection at every surface, reaches the mask at the chief-ray
    angle and leaves for the wafer along -z, but they are not an optical design.
    """

    collector_L: float = 1.0  # distance between the collector foci
    chief_ray_angle: float = np.deg2rad(6.0)
    mask_height: float = 1.60
    if_point: tuple = (-1.90, 0.0, 0.35)
    source_axis: tuple = (0.5, 0.0, 0.866)  # direction plasma -> intermediate focus
    if_to_first: float = 1.0  # intermediate focus -> first illuminator mirror
    illuminator: tuple = ((-0.75, -0.05, 0.45), (-0.35, -0.15, 1.50))
    last_to_mask: float = 0.62
    mask_to_first: float = 0.90
    projection: tuple = (
        (0.0, -0.05, 1.35),
        (0.0, 0.16, 0.80),
        (0.0, -0.20, 1.20),
        (0.0, 0.07, 0.12),
        (0.0, 0.0, 0.50),  # on the axis: the chief ray reaches the wafer along -z
    )

    @property
    def mask_point(self) -> np.ndarray:
        return np.array([0.0, 0.0, self.mask_height])

    @property
    def axis(self) -> np.ndarray:
        z = np.asarray(self.source_axis, float)
        return z / np.linalg.norm(z)

    def points(self) -> list[tuple[str, np.ndarray]]:
        """Chief ray: named points from the intermediate focus to the wafer."""
        c = self.chief_ray_angle
        # the last illuminator mirror and the first projection mirror sit on the two
        # rays that make the chief-ray angle with the mask normal, in the y-z plane
        m_last = self.mask_point - self.last_to_mask * np.array([0.0, np.sin(c), np.cos(c)])
        p_first = self.mask_point + self.mask_to_first * np.array([0.0, np.sin(c), -np.cos(c)])
        f = np.array(self.if_point, float)
        pts = [
            ("intermediate focus", f),
            ("illuminator mirror 1", f + self.if_to_first * self.axis),
        ]
        pts += [
            (f"illuminator mirror {i + 2}", np.array(p)) for i, p in enumerate(self.illuminator)
        ]
        pts += [(f"illuminator mirror {len(self.illuminator) + 2}", m_last)]
        pts += [("mask", self.mask_point), ("projection mirror 1", p_first)]
        pts += [(f"projection mirror {i + 2}", np.array(p)) for i, p in enumerate(self.projection)]
        pts += [("wafer", np.zeros(3))]
        return pts

    def mirrors(self) -> list[dict]:
        """Position, unit normal and incidence angle of every fold mirror and of the
        mask, from the law of reflection applied to the chief ray."""
        pts = self.points()
        out = []
        for k in range(1, len(pts) - 1):
            name, p = pts[k]
            a = p - pts[k - 1][1]
            b = pts[k + 1][1] - p
            a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
            n = b - a
            n = n / np.linalg.norm(n)
            out.append(
                {
                    "name": name,
                    "position": p,
                    "normal": n,
                    "incidence": float(np.arccos(np.clip(-a @ n, -1, 1))),
                    "incoming": a,
                    "outgoing": b,
                }
            )
        return out

    def frames(self) -> dict[str, Transform]:
        """Transforms *into* the machine frame, plus machine -> viewer."""
        zs = self.axis
        Rs = basis(zs)
        t_if = np.asarray(self.if_point, float)
        mask_n = np.array([0.0, 0.0, -1.0])
        # mask x is machine x mirrored so that the frame stays right-handed with z down
        Rm = np.column_stack([[1.0, 0, 0], [0, -1.0, 0], mask_n])
        # viewer: x right, y up, z towards the camera
        Rv = np.array([[1.0, 0, 0], [0, 0, 1.0], [0, -1.0, 0]])
        return {
            "source": Transform("source", "machine", Rs, t_if - self.collector_L * zs),
            "if": Transform("if", "machine", Rs, t_if),
            "mask": Transform("mask", "machine", Rm, self.mask_point),
            "wafer": Transform("wafer", "machine", np.eye(3), np.zeros(3)),
            "viewer": Transform("machine", "viewer", Rv, np.zeros(3)),
        }


def pose_transform(pose6, frame: str = "wafer") -> Transform:
    """Rigid transform of a stage pose ``(x, y, z, rx, ry, rz)`` (small angles are not
    assumed), mapping the body frame into the machine frame."""
    x, y, z, rx, ry, rz = (float(v) for v in pose6)
    R = rotation([0, 0, 1], rz) @ rotation([0, 1, 0], ry) @ rotation([1, 0, 0], rx)
    return Transform(frame, "machine", R, np.array([x, y, z]))
