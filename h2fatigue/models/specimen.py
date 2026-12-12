"""Geometry of the notched specimen of the gradient-flow model (no FEniCSx needed).

Non-dimensional, as in the thesis code and Landmark 2, Appendix B: the rectangle [0, L] x [-H, H]
with L = 4, H = 1, and a V-notch with its mouth on x = 0 (half-width 0.1) and its tip at (0.2, 0).
The crack grows along y = 0.
"""
L, H, NOTCH_HALF_WIDTH, NOTCH_DEPTH = 4.0, 1.0, 0.1, 0.2


def thesis_crack_line_size(dv=8, passes=5):
    """Element size along the crack line of the thesis mesh: 2H/dv, halved by each pass."""
    return 2 * H / (dv * 2 ** passes)
