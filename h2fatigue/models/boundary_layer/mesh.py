"""Structured polar mesh of bilinear quadrilaterals around a crack tip, with B-bar operators.

The domain is half of a disc of radius R centred on the crack tip, theta in [0, pi]: theta = 0 is
the ligament (symmetry line), theta = pi the crack face. Rings are uniform with spacing h inside
the refined band and grow geometrically to R outside it. Angular divisions are graded towards
the ligament.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

_GP = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) / np.sqrt(3)


@dataclass
class PolarMesh:
    p: np.ndarray          # node coordinates (nn, 2), mm
    el: np.ndarray         # element connectivity (ne, 4)
    r: np.ndarray          # ring radii
    th: np.ndarray         # angles of the radial lines
    nid: dict              # (ring, line) -> node number
    Ng: np.ndarray         # shape functions at the 4 Gauss points (4, 4)
    dNdx: np.ndarray       # shape-function gradients (ne, 4, 2, 4)
    wdet: np.ndarray       # Gauss weight x Jacobian determinant (ne, 4)
    B: np.ndarray          # B-bar strain operator, Voigt (xx, yy, zz, engineering xy) (ne, 4, 4, 8)

    @property
    def ne(self):
        return len(self.el)

    @property
    def nn(self):
        return len(self.p)


def build(outer_radius=50.0, h=0.01, band=0.12, n_theta=48, n_coarse=30, grading=1.3):
    """Mesh with element size h inside the band r <= band and n_coarse graded rings outside it."""
    R = outer_radius
    r_fine = np.arange(h, band + 1e-9, h)
    r_coarse = r_fine[-1] * (R / r_fine[-1]) ** (np.arange(1, n_coarse + 1) / n_coarse)
    r = np.r_[0.0, r_fine, r_coarse]
    th = np.pi * (np.arange(n_theta + 1) / n_theta) ** grading
    nodes, nid = [[0.0, 0.0]], {}
    for i in range(1, len(r)):
        for j, t in enumerate(th):
            nid[(i, j)] = len(nodes)
            nodes.append([r[i] * np.cos(t), r[i] * np.sin(t)])
    p = np.array(nodes)
    el = np.array([[0 if i == 0 else nid[(i, j)], nid[(i + 1, j)], nid[(i + 1, j + 1)],
                    0 if i == 0 else nid[(i, j + 1)]] for i in range(len(r) - 1) for j in range(n_theta)])
    ne = len(el)
    Ng = np.array([0.25 * np.array([(1 - a) * (1 - b), (1 + a) * (1 - b), (1 + a) * (1 + b), (1 - a) * (1 + b)])
                   for a, b in _GP])
    dNdx = np.zeros((ne, 4, 2, 4))
    wdet = np.zeros((ne, 4))
    for e in range(ne):
        xe = p[el[e]]
        for g, (xi, eta) in enumerate(_GP):
            dN = 0.25 * np.array([[-(1 - eta), (1 - eta), (1 + eta), -(1 + eta)],
                                  [-(1 - xi), -(1 + xi), (1 + xi), (1 - xi)]])
            J = dN @ xe
            dNdx[e, g] = np.linalg.solve(J, dN)
            wdet[e, g] = np.linalg.det(J)
    B = np.zeros((ne, 4, 4, 8))
    B[:, :, 0, 0::2] = dNdx[:, :, 0]
    B[:, :, 1, 1::2] = dNdx[:, :, 1]
    B[:, :, 3, 0::2] = dNdx[:, :, 1]
    B[:, :, 3, 1::2] = dNdx[:, :, 0]
    # B-bar: replace the volumetric part by its element average (avoids volumetric locking
    # under nearly incompressible plastic flow)
    bvol = B[:, :, 0] + B[:, :, 1]
    bavg = np.einsum("eg,egj->ej", wdet, bvol) / wdet.sum(1)[:, None]
    for k in range(3):
        B[:, :, k] += (bavg[:, None, :] - bvol) / 3
    return PolarMesh(p=p, el=el, r=r, th=th, nid=nid, Ng=Ng, dNdx=dNdx, wdet=wdet, B=B)
