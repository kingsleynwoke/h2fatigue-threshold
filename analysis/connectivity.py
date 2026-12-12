"""Bounds on the level connecting the last high ligament node to the crack face."""

from heapq import heappop, heappush

import numpy as np


def adjacency(elements, nnode, diagonal):
    neighbors = [set() for _ in range(nnode)]
    for cell in elements:
        for i, a in enumerate(cell):
            for j in (1, 2) if diagonal else (1,):
                b = cell[(i + j) % 4]
                if a != b:
                    neighbors[a].add(b)
                    neighbors[b].add(a)
    return neighbors


def widest_path(neighbors, values, seeds):
    """Maximum of the minimum nodal value over all paths from any seed."""
    best = np.full(len(values), -np.inf)
    heap = []
    for i in seeds:
        best[i] = values[i]
        heappush(heap, (-values[i], i))
    while heap:
        negative, i = heappop(heap)
        if -negative < best[i]:
            continue
        for j in neighbors[i]:
            c = min(-negative, values[j])
            if c > best[j]:
                best[j] = c
                heappush(heap, (-c, j))
    return best


def connection(m, values, level=0.95):
    target = m.sym_s[np.flatnonzero(values[m.sym_s] > level)[-1]]
    lower, upper = [
        widest_path(adjacency(m.el, m.nn, diagonal), values, m.face)[target]
        for diagonal in (False, True)
    ]
    assert lower <= upper <= values[m.face].max()
    return {
        "face_max": values[m.face].max(),
        "target_node": int(target),
        "edge_level": lower,
        "cell_level": upper,
    }
