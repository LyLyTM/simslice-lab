"""Exact simulation of slices and sections of simplices.

Paper: Jean-Luc Marichal, "Slices and sections of simplices: formulas,
history, and the state of the art" (arXiv:2612.27755, submitted 17/12/2026).

Setup.  S is an n-simplex, w a nonzero linear form, c_k = w.v_k the values
at the vertices.  With lambda uniform on the probability simplex and
Y = sum_k c_k lambda_k:

  * slice   Vol_n({w.x <= z} n S) / Vol_n(S) = P(Y <= z)
            = DD[(.-z)_-^n : c_0..c_n]                      (Theorem 3.1)
  * section Vol_{n-1}({w.x = z} n S) / Vol_n(S) = ||w|| * M(z|c)
            M(z|c) = n * DD[(.-z)_+^{n-1} : c_0..c_n]       (Theorem 4.1)
            the Curry-Schoenberg B-spline density of Y.
  * medial sections (Proposition 4.3, Corollary 4.6/4.7, Yetter),
  * maximal section of a tetrahedron (Theorem 4.9), uniqueness and the
    critical equation (Proposition 4.8),
  * order statistics / spacings (Section 6.1), B-spline stability (6.2).

Everything rational is computed with fractions.Fraction.  Independent
oracles: confluent divided differences by Hermite interpolation (repeated
knots), the de Boor-Cox recurrence, exact piecewise-polynomial density
integration, and a geometric oracle that clips the simplex by the
halfspace and triangulates the resulting polytope by fan decomposition
(float, Gram determinants).
"""
from fractions import Fraction
from itertools import combinations
from math import comb, factorial, sqrt

__all__ = [
    "slice_rel", "slab_rel", "density", "section_ratio",
    "slice_rel_confluent", "density_confluent", "density_deboor",
    "slice_rel_float", "density_float", "signed_decomposition_terms",
    "density_poly", "moment", "mean_var",
    "two_value_density", "two_value_cdf", "beta_cdf_binomial",
    "det_frac", "simplex_volume_sq", "generalized_cross", "area_vectors",
    "medial_vol_sq", "yetter_sums", "mu_n", "mu_closed",
    "sharpness_simplex", "medial_ratio",
    "tetra_max_section", "max_section_z", "critical_dd",
    "order_stat_nodes", "prop21_volume",
    "clip_vertices", "slice_volume_geom", "section_volume_geom",
    "facet_volumes_sq", "random_simplex", "max_section_ratio_search",
]


def _fr(x):
    return x if isinstance(x, Fraction) else Fraction(x)


def _nodes(c):
    c = [_fr(x) for x in c]
    if len(c) < 2:
        raise ValueError("need at least 2 nodes")
    if all(x == c[0] for x in c):
        raise ValueError("all nodes equal: degenerate simplex direction")
    return c


# ---------------------------------------------------------------------------
# Divided-difference formulas (distinct knots), exact
# ---------------------------------------------------------------------------

def slice_rel(c, z):
    """P(Y <= z), Theorem 3.1 eq. (3.2).  Distinct knots; Fraction exact."""
    c = _nodes(c)
    z = _fr(z)
    n = len(c) - 1
    if len(set(c)) != len(c):
        return slice_rel_confluent(c, z)
    total = Fraction(0)
    for k in range(n + 1):
        if c[k] < z:
            den = Fraction(1)
            for i in range(n + 1):
                if i != k:
                    den *= c[k] - c[i]
            total += (c[k] - z) ** n / den
    return total


def slab_rel(c, z1, z2):
    """Relative volume between two parallel hyperplanes (Remark 3.3(c))."""
    return slice_rel(c, z2) - slice_rel(c, z1)


def density(c, z):
    """B-spline density M(z|c) = n*DD[(.-z)_+^{n-1}], Theorem 4.1/6.2."""
    c = _nodes(c)
    z = _fr(z)
    n = len(c) - 1
    if len(set(c)) != len(c):
        return density_confluent(c, z)
    total = Fraction(0)
    for k in range(n + 1):
        if c[k] > z:
            den = Fraction(1)
            for i in range(n + 1):
                if i != k:
                    den *= c[k] - c[i]
            total += (c[k] - z) ** (n - 1) / den
    return n * total


def section_ratio(c, z, w_norm_sq=Fraction(1)):
    """Vol_{n-1}(section)/Vol_n(S) = ||w|| * M(z|c), returned squared
    when w_norm_sq is given: returns (ratio^2) as Fraction.  Use
    float(section_ratio(...))**0.5 for the ratio itself."""
    m = density(c, z)
    return _fr(w_norm_sq) * m * m


# ---------------------------------------------------------------------------
# Confluent divided differences via Hermite interpolation (repeated knots)
# ---------------------------------------------------------------------------

def _solve_frac(A, b):
    """Gaussian elimination over Fraction; A square nonsingular."""
    n = len(b)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for col in range(n):
        piv = next(r for r in range(col, n) if M[r][col] != 0)
        M[col], M[piv] = M[piv], M[col]
        pv = M[col][col]
        M[col] = [x / pv for x in M[col]]
        for r in range(n):
            if r != col and M[r][col] != 0:
                f = M[r][col]
                M[r] = [x - f * y for x, y in zip(M[r], M[col])]
    return [M[i][n] for i in range(n)]


def _hermite_dd(c, f_derivs):
    """n-th divided difference of f at nodes c (with repetition), where
    f_derivs(a, j) = f^{(j)}(a).  Coefficient of x^n in the Hermite
    interpolant."""
    n = len(c) - 1
    groups = []
    for a in c:
        if groups and groups[-1][0] == a:
            groups[-1][1] += 1
        else:
            # collect multiplicities regardless of order
            for g in groups:
                if g[0] == a:
                    g[1] += 1
                    break
            else:
                groups.append([a, 1])
    rows, rhs = [], []
    for a, mult in groups:
        for j in range(mult):
            row = []
            for p in range(n + 1):
                if p < j:
                    row.append(Fraction(0))
                else:
                    coef = Fraction(1)
                    for t in range(j):
                        coef *= (p - t)
                    row.append(coef * a ** (p - j))
            rows.append(row)
            rhs.append(f_derivs(a, j))
    sol = _solve_frac(rows, rhs)
    return sol[n]


def slice_rel_confluent(c, z):
    """Theorem 3.1 for arbitrary (possibly repeated) knots, exact.
    f(t) = (t-z)_-^n is C^{n-1}; derivatives needed are j <= n-1 because
    not all knots coincide."""
    c = _nodes(c)
    z = _fr(z)
    n = len(c) - 1

    def f_derivs(a, j):
        if a >= z:
            return Fraction(0)
        coef = Fraction(1)
        for t in range(j):
            coef *= (n - t)
        return coef * (a - z) ** (n - j)

    return _hermite_dd(c, f_derivs)


def density_confluent(c, z):
    """M(z|c) for repeated knots, exact, for z not a knot of multiplicity
    n (where the density may jump; use density_poly one-sided there)."""
    c = _nodes(c)
    z = _fr(z)
    n = len(c) - 1
    if sum(1 for a in c if a == z) >= n and n >= 2:
        raise ValueError("density may jump at a knot of multiplicity n; "
                         "use density_poly for one-sided values")

    def g_derivs(a, j):
        # g(t) = (t-z)_+^{n-1}
        if a <= z:
            return Fraction(0)
        coef = Fraction(1)
        for t in range(j):
            coef *= (n - 1 - t)
        return coef * (a - z) ** (n - 1 - j)

    return n * _hermite_dd(c, g_derivs)


# ---------------------------------------------------------------------------
# de Boor-Cox recurrence (numerically stable, Section 6.2)
# ---------------------------------------------------------------------------

def density_deboor(c, z):
    """M(z|c) by the de Boor-Cox recurrence.  Works with float or
    Fraction inputs (type follows z).  Knots sorted internally."""
    t = sorted(c)
    n = len(t) - 1
    if z <= t[0] or z >= t[-1]:
        # one-sided limits handled by caller; density vanishes outside,
        # and at the endpoints unless a knot has multiplicity n
        if z < t[0] or z > t[-1]:
            return z * 0
    # B-spline basis N_{0,n-1} with knots t_0..t_n; M = n/(t_n-t_0) * N
    # de Boor triangle for the single basis function.
    # Level 0: N_{i,0} = 1 on [t_i, t_{i+1}).
    N = []
    for i in range(n):
        if t[i] <= z < t[i + 1] or (z == t[-1] and i == n - 1 and t[i] < t[i + 1]):
            N.append(z * 0 + 1)
        else:
            N.append(z * 0)
    for deg in range(1, n):
        new = []
        for i in range(n - deg):
            val = z * 0
            d1 = t[i + deg] - t[i]
            if d1 != 0:
                val += (z - t[i]) / d1 * N[i]
            d2 = t[i + deg + 1] - t[i + 1]
            if d2 != 0:
                val += (t[i + deg + 1] - z) / d2 * N[i + 1]
            new.append(val)
        N = new
    return n / (t[-1] - t[0]) * N[0]


def slice_rel_float(c, z):
    """Naive float evaluation of (3.2): the numerically delicate form of
    Remark 3.3(b)."""
    n = len(c) - 1
    total = 0.0
    for k in range(n + 1):
        if c[k] < z:
            den = 1.0
            for i in range(n + 1):
                if i != k:
                    den *= c[k] - c[i]
            total += (c[k] - z) ** n / den
    return total


def density_float(c, z):
    n = len(c) - 1
    total = 0.0
    for k in range(n + 1):
        if c[k] > z:
            den = 1.0
            for i in range(n + 1):
                if i != k:
                    den *= c[k] - c[i]
            total += (c[k] - z) ** (n - 1) / den
    return n * total


def signed_decomposition_terms(c, z):
    """Lemma 3.5/3.6 signed decomposition: relative slice volume as
    sum_k (-1)^k (z-c_k)_+^n / prod_{i!=k}|c_k-c_i|  (nodes sorted).
    Returns the list of signed terms (Fraction)."""
    t = sorted(_nodes(c))
    z = _fr(z)
    n = len(t) - 1
    terms = []
    for k in range(n + 1):
        if z <= t[k]:
            terms.append(Fraction(0))
            continue
        den = Fraction(1)
        for i in range(n + 1):
            if i != k:
                den *= abs(t[k] - t[i])
        terms.append(((-1) ** k) * (z - t[k]) ** n / den)
    return terms


# ---------------------------------------------------------------------------
# Piecewise-polynomial density and exact moments
# ---------------------------------------------------------------------------

def _interp_poly(xs, ys):
    """Coefficients (ascending) of interpolating polynomial, Fraction."""
    n = len(xs)
    A = [[x ** p for p in range(n)] for x in xs]
    return _solve_frac(A, list(ys))


def density_poly(c, lo, hi):
    """Coefficients of M(.|c) on the open interval (lo,hi) between
    consecutive distinct knots (degree <= n-1), exact.  Evaluating at lo
    or hi gives the one-sided limit from inside."""
    c = _nodes(c)
    n = len(c) - 1
    lo, hi = _fr(lo), _fr(hi)
    xs = [lo + (hi - lo) * Fraction(j + 1, n + 1) for j in range(n)]
    ys = [density_confluent(c, x) for x in xs]
    return _interp_poly(xs, ys)


def _poly_eval(coef, x):
    return sum(a * x ** p for p, a in enumerate(coef))


def moment(c, p):
    """E[Y^p] exactly, integrating the piecewise-polynomial density."""
    c = _nodes(c)
    knots = sorted(set(c))
    total = Fraction(0)
    for lo, hi in zip(knots, knots[1:]):
        coef = density_poly(c, lo, hi)
        for j, a in enumerate(coef):
            total += a * (hi ** (j + p + 1) - lo ** (j + p + 1)) / (j + p + 1)
    return total


def mean_var(c):
    """Closed forms: E[Y] = mean(c);
    Var(Y) = ((n+1) sum c^2 - (sum c)^2) / ((n+1)^2 (n+2))."""
    c = _nodes(c)
    n = len(c) - 1
    s1 = sum(c)
    s2 = sum(x * x for x in c)
    mean = s1 / (n + 1)
    var = ((n + 1) * s2 - s1 * s1) / ((n + 1) ** 2 * (n + 2))
    return mean, var


# ---------------------------------------------------------------------------
# Two-valued knots: beta / Bernstein form (Proposition 4.3 proof)
# ---------------------------------------------------------------------------

def two_value_density(a, r, b, s, z):
    """Nodes a (x r), b (x s), n = r+s-1: Y = a + (b-a)*Beta(s, r), so
    M(z) = n!/((r-1)!(s-1)!) (z-a)^{s-1}(b-z)^{r-1}/(b-a)^n
    (Bernstein/beta form; cf. Remark 4.4 profile (1-t)^{r-1} t^{s-1})."""
    a, b, z = _fr(a), _fr(b), _fr(z)
    n = r + s - 1
    if z <= a or z >= b:
        return Fraction(0)
    return (Fraction(factorial(n), factorial(r - 1) * factorial(s - 1))
            * (z - a) ** (s - 1) * (b - z) ** (r - 1) / (b - a) ** n)


def beta_cdf_binomial(r, s, t):
    """P(Beta(s,r) <= t) = regularized incomplete beta I_t(s,r) as a
    binomial tail: sum_{j=s}^{r+s-1} C(r+s-1, j) t^j (1-t)^{r+s-1-j}."""
    t = _fr(t)
    n = r + s - 1
    return sum(Fraction(comb(n, j)) * t ** j * (1 - t) ** (n - j)
               for j in range(s, n + 1))


def two_value_cdf(a, r, b, s, z):
    a, b, z = _fr(a), _fr(b), _fr(z)
    if z <= a:
        return Fraction(0)
    if z >= b:
        return Fraction(1)
    return beta_cdf_binomial(r, s, (z - a) / (b - a))


# ---------------------------------------------------------------------------
# Simplex geometry: determinants, area vectors, medial sections
# ---------------------------------------------------------------------------

def det_frac(M):
    n = len(M)
    A = [[_fr(x) for x in row] for row in M]
    det = Fraction(1)
    for col in range(n):
        piv = None
        for r in range(col, n):
            if A[r][col] != 0:
                piv = r
                break
        if piv is None:
            return Fraction(0)
        if piv != col:
            A[col], A[piv] = A[piv], A[col]
            det = -det
        det *= A[col][col]
        for r in range(col + 1, n):
            if A[r][col] != 0:
                f = A[r][col] / A[col][col]
                A[r] = [x - f * y for x, y in zip(A[r], A[col])]
    return det


def simplex_volume_sq(vertices):
    """Vol_n(S)^2 = det(V)^2/(n!)^2, eq. (2.1).  vertices: n+1 points
    in R^n, rational."""
    n = len(vertices) - 1
    V = [[_fr(vertices[k][j]) for k in range(n + 1)] for j in range(n)]
    V.append([Fraction(1)] * (n + 1))
    d = det_frac(V)
    return d * d / factorial(n) ** 2


def generalized_cross(vectors):
    """u_1 x ... x u_{n-1} in R^n: w.y = det[u_1..u_{n-1} y]."""
    n = len(vectors) + 1
    out = []
    for j in range(n):
        # cofactor: (-1)^{j+n} det of matrix deleting row j, columns u_i
        M = [[_fr(vectors[i][r]) for i in range(n - 1)]
             for r in range(n) if r != j]
        out.append(((-1) ** (j + n)) * det_frac(M))
    return out


def _sub(a, b):
    return [x - y for x, y in zip(a, b)]


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def area_vectors(vertices):
    """Outer area vectors n_k of the facets (length = facet volume).
    Exact Fraction vectors; sum is zero (Minkowski)."""
    n = len(vertices) - 1
    V = [[_fr(x) for x in v] for v in vertices]
    out = []
    for k in range(n + 1):
        others = [i for i in range(n + 1) if i != k]
        base = V[others[0]]
        edges = [_sub(V[i], base) for i in others[1:]]
        w = generalized_cross(edges)
        w = [x / factorial(n - 1) for x in w]
        # outward: opposite to the direction of v_k from the facet
        if _dot(w, _sub(V[k], base)) > 0:
            w = [-x for x in w]
        out.append(w)
    return out


def facet_volumes_sq(vertices):
    return [_dot(nk, nk) for nk in area_vectors(vertices)]


def medial_vol_sq(vertices, R):
    """Vol_{n-1}(H_R n S)^2 by Corollary 4.6 eq. (4.6), exact."""
    n = len(vertices) - 1
    r = len(R)
    nk = area_vectors(vertices)
    s = [sum(nk[k][j] for k in R) for j in range(n)]
    coef = Fraction(comb(n - 1, r - 1), 2 ** (n - 1))
    return coef * coef * _dot(s, s)


def yetter_sums(vertices):
    """For each r=1..n: sum_{|R|=r} Vol(H_R)^2, and the facet sum.
    Corollary 4.7/Yetter eq. (4.7):
    sum = C(n-1,r-1)^3 / 4^{n-1} * sum_k Vol(F_k)^2."""
    n = len(vertices) - 1
    facet = sum(facet_volumes_sq(vertices))
    sums = {}
    for r in range(1, n + 1):
        sums[r] = sum(medial_vol_sq(vertices, R)
                      for R in combinations(range(n + 1), r))
    return sums, facet


def mu_n(n):
    """Corollary 4.7 constant: max_r C(n-1,r-1) min(r,n+1-r)/2^{n-1}."""
    return max(Fraction(comb(n - 1, r - 1) * min(r, n + 1 - r), 2 ** (n - 1))
               for r in range(1, n + 1))


def mu_closed(n):
    """Closed forms from the proof: mu_{2m} = m/4^m C(2m,m),
    mu_{2m-1} = (2m/(2m-1)) mu_{2m}."""
    if n % 2 == 0:
        m = n // 2
        return Fraction(m * comb(2 * m, m), 4 ** m)
    m = (n + 1) // 2
    return Fraction(2 * m, 2 * m - 1) * mu_closed(2 * m)


def sharpness_simplex(n, r, eps):
    """Simplex from the sharpness proof of Corollary 4.7: area-vector
    directions u_k = u + eps*a_k (k<r), -(r/s)u + eps*a_k (k>=r),
    sum a_k = 0; S = {x : u_k.x <= 1}.  Returns vertices (Fraction)."""
    eps = _fr(eps)
    s = n + 1 - r
    # deterministic generic a_k with sum zero (LCG, values in [-3,3])
    state = 1234567 + 97 * n + r
    a = []
    for k in range(n + 1):
        row = []
        for j in range(n):
            state = (1103515245 * state + 12345) % (2 ** 31)
            row.append(Fraction(state % 7 - 3))
        a.append(row)
    for j in range(n):
        a[-1][j] -= sum(a[k][j] for k in range(n + 1))
    u = []
    for k in range(n + 1):
        base = Fraction(1) if k < r else Fraction(-r, s)
        row = [eps * a[k][j] for j in range(n)]
        row[0] += base
        u.append(row)
    # vertex v_k: u_i.v_k = 1 for all i != k
    vertices = []
    for k in range(n + 1):
        rows = [u[i] for i in range(n + 1) if i != k]
        vertices.append(_solve_frac(rows, [Fraction(1)] * n))
    return vertices


def medial_ratio(vertices, R):
    """Vol(H_R)/max_k Vol(F_k) as float."""
    mv = float(medial_vol_sq(vertices, R)) ** 0.5
    mf = max(float(x) for x in facet_volumes_sq(vertices)) ** 0.5
    return mv / mf


# ---------------------------------------------------------------------------
# Maximal sections
# ---------------------------------------------------------------------------

def tetra_max_section(c):
    """Theorem 4.9: c sorted distinct 4 nodes; returns (z*, sigma) with
    max section / Vol_3 = 3||w||/sigma, i.e. M(z*) = 3/sigma."""
    t = sorted(_fr(x) for x in c)
    assert len(t) == 4 and len(set(t)) == 4
    sigma = t[2] + t[3] - t[0] - t[1]
    zstar = (t[2] * t[3] - t[0] * t[1]) / sigma
    return zstar, sigma


def critical_dd(c, z):
    """DD[(.-z)_-^{n-2} : c] (Proposition 4.8 critical equation), exact
    for distinct knots, n>=3."""
    c = _nodes(c)
    z = _fr(z)
    n = len(c) - 1
    total = Fraction(0)
    for k in range(n + 1):
        if c[k] < z:
            den = Fraction(1)
            for i in range(n + 1):
                if i != k:
                    den *= c[k] - c[i]
            total += (c[k] - z) ** (n - 2) / den
    return total


def max_section_z(c, iters=200):
    """z* maximizing M(z|c) by bisection on the critical equation
    (float).  Distinct knots assumed."""
    t = sorted(float(x) for x in c)
    lo, hi = t[0], t[-1]
    # derivative sign: M'(z) = -n(n-1) DD[(.-z)_-^{n-2}] ... sign flips once
    def g(z):
        return float(critical_dd([Fraction(x).limit_denominator(10 ** 12)
                                  for x in t], Fraction(z).limit_denominator(10 ** 12)))
    glo = g((lo + hi) / 2)
    for _ in range(iters):
        mid = (lo + hi) / 2
        # M increasing iff critical_dd < 0 for n>=3 (checked in tests);
        # use ternary-safe fallback: compare density at mid+-delta
        d = (hi - lo) * 1e-4 + 1e-12
        if density_float(t, mid + d) > density_float(t, mid - d):
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


# ---------------------------------------------------------------------------
# Order statistics (Section 6.1) and Proposition 2.1
# ---------------------------------------------------------------------------

def order_stat_nodes(a):
    """L = sum_{i=1}^n a_i U_{i:n} = sum_k c_k lambda_k with
    c_k = sum_{i=k+1}^n a_i (c_n = 0)."""
    a = [_fr(x) for x in a]
    n = len(a)
    return [sum(a[k:], Fraction(0)) for k in range(n)] + [Fraction(0)]


def prop21_volume(A):
    """Proposition 2.1: simplex {a_i0 + sum_j a_ij x_j <= 0}; returns
    (vertices, Vol^2) or None if not a bounded full-dimensional simplex."""
    m = len(A)          # n+1 inequalities
    n = m - 1
    A = [[_fr(x) for x in row] for row in A]
    detA = det_frac(A)
    if detA == 0:
        return None
    cof = []
    for i in range(m):
        row = []
        for j in range(m):
            minor = [[A[r][cc] for cc in range(m) if cc != j]
                     for r in range(m) if r != i]
            row.append(((-1) ** (i + j)) * det_frac(minor))
        cof.append(row)
    if any(detA * cof[i][0] >= 0 for i in range(m)):
        return None
    vertices = [[cof[i][j] / cof[i][0] for j in range(1, m)]
                for i in range(m)]
    vol = abs(detA) ** n / (factorial(n)
                             * _prod(abs(cof[i][0]) for i in range(m)))
    return vertices, vol * vol


def _prod(xs):
    out = Fraction(1)
    for x in xs:
        out *= x
    return out


# ---------------------------------------------------------------------------
# Geometric oracle: clip + fan triangulation (float)
# ---------------------------------------------------------------------------

def clip_vertices(vertices, w, z):
    """Vertices of {w.x <= z} n conv(vertices): inside vertices plus
    edge/hyperplane intersections (float)."""
    V = [[float(x) for x in v] for v in vertices]
    w = [float(x) for x in w]
    z = float(z)
    vals = [sum(wi * xi for wi, xi in zip(w, v)) for v in V]
    out = [v for v, val in zip(V, vals) if val <= z + 1e-12]
    for i, j in combinations(range(len(V)), 2):
        if (vals[i] - z) * (vals[j] - z) < 0:
            t = (z - vals[i]) / (vals[j] - vals[i])
            out.append([V[i][d] + t * (V[j][d] - V[i][d])
                        for d in range(len(w))])
    return out


def _facet_planes(vertices):
    """Outward facet planes (a, rhs): a.x <= rhs, from area vectors."""
    nk = area_vectors(vertices)
    planes = []
    for k, a in enumerate(nk):
        af = [float(x) for x in a]
        # facet opposite v_k contains every other vertex
        p = vertices[0] if k != 0 else vertices[1]
        rhs = sum(ai * float(xi) for ai, xi in zip(af, p))
        planes.append((af, rhs))
    return planes


def _orthonormal(rows):
    basis = []
    for r in rows:
        v = list(r)
        for b in basis:
            d = sum(x * y for x, y in zip(v, b))
            v = [x - d * y for x, y in zip(v, b)]
        norm = sqrt(sum(x * x for x in v))
        if norm > 1e-12:
            basis.append([x / norm for x in v])
    return basis


def _polytope_volume(verts, planes, dim, constraints):
    """Volume (dim-dimensional) of convex polytope with given vertices,
    lying in the affine subspace orthogonal to `constraints`, bounded by
    planes a.x<=rhs.  Fan decomposition from verts[0]."""
    if dim == 0:
        return 1.0
    # deduplicate vertices
    uniq = []
    for v in verts:
        if all(sqrt(sum((x - y) ** 2 for x, y in zip(v, u))) > 1e-9
               for u in uniq):
            uniq.append(v)
    verts = uniq
    if len(verts) < dim + 1:
        return 0.0
    if dim == 1:
        return max(sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))
                   for a, b in combinations(verts, 2))
    v0 = verts[0]
    basis = _orthonormal(constraints)
    total = 0.0
    seen = []
    for a, rhs in planes:
        if abs(sum(ai * xi for ai, xi in zip(a, v0)) - rhs) < 1e-9:
            continue  # facet through v0: not in the fan
        facet = [v for v in verts
                 if abs(sum(ai * xi for ai, xi in zip(a, v)) - rhs) < 1e-7]
        if len(facet) < dim:
            continue
        key = tuple(sorted(tuple(round(x, 7) for x in v) for v in facet))
        if key in seen:
            continue
        seen.append(key)
        # height: distance from v0 to facet hull inside the subspace
        aproj = list(a)
        for b in basis:
            d = sum(x * y for x, y in zip(aproj, b))
            aproj = [x - d * y for x, y in zip(aproj, b)]
        norm = sqrt(sum(x * x for x in aproj))
        if norm < 1e-12:
            continue
        height = (rhs - sum(ai * xi for ai, xi in zip(a, v0))) / norm
        if height <= 0:
            continue
        fvol = _polytope_volume(facet, planes, dim - 1,
                                constraints + [a])
        total += fvol * height / dim
    return total


def slice_volume_geom(vertices, w, z):
    """Vol_n({w.x<=z} n S) by clipping + fan triangulation (float)."""
    n = len(vertices) - 1
    verts = clip_vertices(vertices, w, z)
    planes = _facet_planes(vertices)
    planes.append(([float(x) for x in w], float(z)))
    return _polytope_volume(verts, planes, n, [])


def section_volume_geom(vertices, w, z):
    """Vol_{n-1}({w.x=z} n S) by edge intersections + fan (float)."""
    n = len(vertices) - 1
    V = [[float(x) for x in v] for v in vertices]
    wf = [float(x) for x in w]
    vals = [sum(wi * xi for wi, xi in zip(wf, v)) for v in V]
    verts = [V[i] for i in range(len(V)) if abs(vals[i] - z) < 1e-12]
    for i, j in combinations(range(len(V)), 2):
        if (vals[i] - z) * (vals[j] - z) < 0:
            t = (z - vals[i]) / (vals[j] - vals[i])
            verts.append([V[i][d] + t * (V[j][d] - V[i][d])
                          for d in range(n)])
    planes = _facet_planes(vertices)
    return _polytope_volume(verts, planes, n - 1, [wf])


# ---------------------------------------------------------------------------
# Random simplices and extremal-section search (float)
# ---------------------------------------------------------------------------

def random_simplex(n, rng, scale=3):
    while True:
        V = [[Fraction(rng.randint(-scale, scale)) for _ in range(n)]
             for _ in range(n + 1)]
        if simplex_volume_sq(V) > 0:
            return V


def max_section_ratio_search(vertices, rng, tries=400):
    """Largest section found over random directions (z optimized by
    ternary search on M), divided by the largest facet volume.
    Returns (ratio, direction)."""
    n = len(vertices) - 1
    V = [[float(x) for x in v] for v in vertices]
    vol = float(simplex_volume_sq(vertices)) ** 0.5
    max_facet = max(float(x) for x in facet_volumes_sq(vertices)) ** 0.5
    best, best_w = 0.0, None
    for _ in range(tries):
        w = [rng.gauss(0, 1) for _ in range(n)]
        norm = sqrt(sum(x * x for x in w))
        w = [x / norm for x in w]
        c = sorted(sum(wi * xi for wi, xi in zip(w, v)) for v in V)
        if len(set(round(x, 9) for x in c)) < n + 1:
            continue
        lo, hi = c[0], c[-1]
        for _ in range(80):
            m1 = lo + (hi - lo) / 3
            m2 = hi - (hi - lo) / 3
            if density_float(c, m1) < density_float(c, m2):
                lo = m1
            else:
                hi = m2
        area = vol * density_float(c, (lo + hi) / 2)  # ||w||=1
        if area / max_facet > best:
            best, best_w = area / max_facet, w
    return best, best_w
