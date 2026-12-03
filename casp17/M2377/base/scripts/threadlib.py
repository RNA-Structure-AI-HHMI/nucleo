"""Topology primitives for detecting protein-through-RNA-ring threading.

Two independent measures (must agree on flagged cases):
  (1) Gauss linking number Lk(A,B) between two CLOSED oriented polygons, computed
      exactly via the Klenin-Langowski (2000) signed-solid-angle sum. Surface-free,
      integer for closed curves. This is the rigorous topological invariant.
  (2) Signed surface-piercing count of an OPEN protein backbone through a spanning
      (fan) surface of an RNA loop. Localizes WHICH protein residues pass through.
      Equals Lk when the protein is closed outside the loop's surface.

The RNA backbone is a spanning tree of the (backbone u base-pair) graph, so every
base pair (i,j) + the backbone arc i..j is a fundamental cycle ("covalently-closed
ring"). Scanning Lk over all base-pair loops is a complete integer cycle basis.
"""
from __future__ import annotations
import numpy as np

# ---------------------------------------------------------------------------
# Gauss linking number of two CLOSED polygons (Klenin-Langowski exact)
# ---------------------------------------------------------------------------

def _unit(v, eps=1e-12):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, eps)


def linking_number(A, B):
    """Exact Gauss linking number of closed polygons A (m,3) and B (n,3).

    Segment i of A: A[i] -> A[(i+1)%m]. Likewise B. Returns a float that is an
    integer (to ~1e-6) for two genuinely closed curves; we round at the call site.
    Vectorized over all m*n segment pairs.
    """
    A = np.asarray(A, float); B = np.asarray(B, float)
    m, n = len(A), len(B)
    A2 = np.roll(A, -1, axis=0)  # segment ends for A
    B2 = np.roll(B, -1, axis=0)
    # broadcast: i over A-segments (m), j over B-segments (n)
    r1 = A[:, None, :]            # (m,1,3) seg1 start
    r2 = A2[:, None, :]           # seg1 end
    r3 = B[None, :, :]            # (1,n,3) seg2 start
    r4 = B2[None, :, :]           # seg2 end
    r13 = r3 - r1; r14 = r4 - r1; r23 = r3 - r2; r24 = r4 - r2
    n1 = _unit(np.cross(r13, r14))
    n2 = _unit(np.cross(r14, r24))
    n3 = _unit(np.cross(r24, r23))
    n4 = _unit(np.cross(r23, r13))
    def dot(a, b): return np.clip(np.sum(a * b, axis=-1), -1.0, 1.0)
    omega = (np.arcsin(dot(n1, n2)) + np.arcsin(dot(n2, n3))
             + np.arcsin(dot(n3, n4)) + np.arcsin(dot(n4, n1)))
    r34 = r4 - r3; r12 = r2 - r1
    sign = np.sign(np.sum(np.cross(r34, r12) * r13, axis=-1))
    return float(np.sum(sign * omega) / (4.0 * np.pi))


# ---------------------------------------------------------------------------
# Protein chain closure (open CA trace -> closed polygon, arc routed far away)
# ---------------------------------------------------------------------------

def close_chain(ca, far_point):
    """Close an open CA polyline by routing C-term -> far_point -> N-term.

    far_point is placed far outside every RNA loop so the closure arc never
    pierces a loop surface; the resulting Lk is then closure-independent.
    """
    ca = np.asarray(ca, float)
    return np.vstack([ca, far_point[None, :]])


# ---------------------------------------------------------------------------
# Base-pair fundamental-cycle loops (arc i..j + chord), oriented
# ---------------------------------------------------------------------------

def bp_loop_polygon(c1p, i0, j0):
    """Closed polygon for the ring closed by a base pair between array indices
    i0<j0: C1' of residues i0, i0+1, ..., j0, then implicitly back to i0.
    """
    return c1p[i0:j0 + 1]


# ---------------------------------------------------------------------------
# Surface piercing: signed count of open protein segments through a fan surface
# ---------------------------------------------------------------------------

def fan_triangles(loop_poly):
    """Fan-triangulate a closed polygon from its centroid. Returns (centroid,
    list of (v_a, v_b)) edge pairs; triangle k = (centroid, loop[k], loop[k+1])."""
    c = loop_poly.mean(axis=0)
    tris = []
    L = len(loop_poly)
    for k in range(L):
        tris.append((loop_poly[k], loop_poly[(k + 1) % L]))
    return c, tris


def seg_tri_intersect(p0, p1, a, b, c):
    """Signed crossing of segment p0->p1 through triangle (a,b,c).
    Returns +1/-1 (sign by triangle normal vs segment direction) or 0."""
    u = b - a; v = c - a; nrm = np.cross(u, v)
    d = p1 - p0
    denom = np.dot(nrm, d)
    if abs(denom) < 1e-12:
        return 0
    t = np.dot(nrm, a - p0) / denom
    if t < 0.0 or t > 1.0:
        return 0
    P = p0 + t * d
    # barycentric inside test
    w = P - a
    uu = np.dot(u, u); uv = np.dot(u, v); vv = np.dot(v, v)
    wu = np.dot(w, u); wv = np.dot(w, v)
    D = uv * uv - uu * vv
    if abs(D) < 1e-12:
        return 0
    s = (uv * wv - vv * wu) / D
    r = (uv * wu - uu * wv) / D
    if s < 0 or r < 0 or (s + r) > 1:
        return 0
    return 1 if denom > 0 else -1


def pierce_count(loop_poly, ca_open):
    """Net signed crossings of the OPEN protein CA polyline through the fan
    surface of loop_poly. Returns (net, [residue-segment indices that cross])."""
    c, tris = fan_triangles(loop_poly)
    net = 0; crossers = []
    for s in range(len(ca_open) - 1):
        p0 = ca_open[s]; p1 = ca_open[s + 1]
        sc = 0
        for (va, vb) in tris:
            sc += seg_tri_intersect(p0, p1, c, va, vb)
        if sc != 0:
            net += sc; crossers.append((s, sc))
    return net, crossers


# ---------------------------------------------------------------------------
# Self-test: Hopf link (Lk=+/-1) and unlink (Lk=0)
# ---------------------------------------------------------------------------

def _circle(n, R, center, normal):
    normal = _unit(np.asarray(normal, float))
    a = np.array([1.0, 0, 0]) if abs(normal[0]) < 0.9 else np.array([0, 1.0, 0])
    e1 = _unit(np.cross(normal, a)); e2 = np.cross(normal, e1)
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return center + R * (np.cos(t)[:, None] * e1 + np.sin(t)[:, None] * e2)


if __name__ == "__main__":
    # Hopf link: two circles interlocked -> |Lk| = 1
    c1 = _circle(64, 2.0, np.array([0, 0, 0.]), [0, 0, 1])
    c2 = _circle(64, 2.0, np.array([2.0, 0, 0.]), [1, 0, 0])
    lk = linking_number(c1, c2)
    print(f"Hopf link Lk = {lk:+.6f}  (expect +/-1)")
    # Unlink: two far-apart coplanar-ish circles -> Lk = 0
    c3 = _circle(64, 2.0, np.array([0, 0, 0.]), [0, 0, 1])
    c4 = _circle(64, 2.0, np.array([10.0, 0, 0.]), [0, 0, 1])
    lk0 = linking_number(c3, c4)
    print(f"Unlink   Lk = {lk0:+.6f}  (expect 0)")
    # Surface-pierce sanity: a straight segment through circle c1 -> net 1
    seg = np.array([[0, 0, -5.0], [0, 0, 5.0]])
    net, cr = pierce_count(c1, seg)
    print(f"pierce(segment through circle) net = {net}  (expect +/-1)")
    seg2 = np.array([[5, 0, -5.0], [5, 0, 5.0]])  # misses the circle
    net2, _ = pierce_count(c1, seg2)
    print(f"pierce(segment beside circle) net = {net2}  (expect 0)")
