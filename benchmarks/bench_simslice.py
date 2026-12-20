"""Benchmark: exact simulation of slices/sections of simplices
(arXiv:2612.27755).  15 tables.  Run: python3 benchmarks/bench_simslice.py
"""
import random
import sys
import time
from collections import Counter
from fractions import Fraction as F
from math import comb, sqrt

sys.path.insert(0, ".")
from simslice_lab.core import *  # noqa: F401,F403

T0 = time.time()


def table(title):
    print(f"\n=== {title} ===")


def fmt(x, d=4):
    return f"{float(x):.{d}f}"


# 1 ---------------------------------------------------------------------
table("1. Slice CDF / section density, c=(0,1,3,6) (Thm 3.1/4.1)")
c = [0, 1, 3, 6]
for z in [F(i, 2) for i in range(13)]:
    print(f"z={fmt(z,1)} F={fmt(slice_rel(c,z))} M={fmt(density(c,z))} "
          f"F_exact={slice_rel(c,z)}")

# 2 ---------------------------------------------------------------------
table("2. Geometric oracle vs formula (clip + fan triangulation)")
rng = random.Random(11)
worst_s = worst_e = 0.0
for n in (2, 3, 4, 5):
    for _ in range(30):
        V = random_simplex(n, rng)
        w = [rng.randint(-2, 3) for _ in range(n)]
        if all(x == 0 for x in w):
            continue
        cc = [sum(wi * xi for wi, xi in zip(w, v)) for v in V]
        if len(set(cc)) < n + 1:
            continue
        z = (min(cc) + max(cc)) / 2
        vol = float(simplex_volume_sq(V)) ** 0.5
        worst_s = max(worst_s, abs(slice_volume_geom(V, w, float(z)) / vol
                                   - float(slice_rel(cc, z))))
        wn = sqrt(sum(x * x for x in w))
        worst_e = max(worst_e, abs(section_volume_geom(V, w, float(z))
                                   - vol * wn * float(density(cc, z))))
print(f"max |geom-formula|: slice ratio {worst_s:.2e}, section vol {worst_e:.2e}")

# 3 ---------------------------------------------------------------------
table("3. Repeated knots: confluent DD = beta closed form (Prop 4.3)")
for r, s in [(2, 1), (2, 2), (3, 2), (2, 5), (4, 4)]:
    cc = [F(0)] * r + [F(1)] * s
    row = [fmt(slice_rel(cc, F(i, 4))) for i in range(5)]
    print(f"r={r} s={s} F(0,.25,.5,.75,1)={row} M(.5)={fmt(density(cc, F(1,2)))}")

# 4 ---------------------------------------------------------------------
table("4. Signed decomposition cancellation (Lemma 3.5/3.6), c=0..n, z=n/2")
for n in (3, 5, 8, 10, 15, 20):
    terms = signed_decomposition_terms([F(i) for i in range(n + 1)], F(n, 2))
    print(f"n={n} sum={fmt(sum(terms))} sum|terms|={fmt(sum(abs(t) for t in terms),2)} "
          f"cancellation x{fmt(sum(abs(t) for t in terms)/sum(terms),1)}")

# 5 ---------------------------------------------------------------------
table("5. Numerical stability: equally spaced knots, M(1/2) (Remark 3.3b)")
for n in (10, 20, 30, 40, 50, 60):
    cc = [F(i, n) for i in range(n + 1)]
    exact = float(density(cc, F(1, 2)))
    cf = [float(x) for x in cc]
    print(f"n={n} exact={exact:.12f} naive_err={abs(density_float(cf,0.5)-exact):.2e} "
          f"deboor_err={abs(density_deboor(cf,0.5)-exact):.2e}")

# 6 ---------------------------------------------------------------------
table("6. Moments: piecewise-polynomial integration vs closed form")
for cc in ([0, 1, 3], [0, 0, 1, 1], [-2, 0, 0, 5, 5], [1, 2, 4, 8, 16]):
    mean, var = mean_var(cc)
    print(f"c={cc} E={mean} Var={var} E[Y^3]={moment(cc,3)} "
          f"int M={moment(cc,0)}")

# 7 ---------------------------------------------------------------------
table("7. Medial sections / Yetter sums (Cor 4.6/4.7), random simplices")
rng = random.Random(4)
for n in range(2, 8):
    V = random_simplex(n, rng)
    sums, facet = yetter_sums(V)
    ok = all(sums[r] == F(comb(n - 1, r - 1) ** 3, 4 ** (n - 1)) * facet
             for r in sums)
    print(f"n={n} Yetter exact={ok} sum_r Vol(H_r)^2/Vol(F)^2="
          f"{[fmt(sums[r]/facet,3) for r in sums]}")

# 8 ---------------------------------------------------------------------
table("8. mu_n: medial vs largest facet (Cor 4.7)")
print("n:    " + " ".join(f"{n:>7}" for n in range(2, 16)))
print("mu_n: " + " ".join(f"{fmt(mu_n(n),3):>7}" for n in range(2, 16)))
print("mu_n>1 iff n=5 or n>=7; mu_n ~ sqrt(n/(2pi)):",
      [fmt(mu_n(n) / sqrt(n / (2 * 3.141592653589793)), 3)
       for n in (20, 50, 100, 200)])

# 9 ---------------------------------------------------------------------
table("9. Sharpness construction eps->0 (proof of Cor 4.7)")
for n, r in [(3, 2), (4, 2), (5, 3), (6, 3), (7, 4)]:
    ratios = [medial_ratio(sharpness_simplex(n, r, eps), tuple(range(r)))
              for eps in (F(1, 2), F(1, 10), F(1, 100), F(1, 1000))]
    print(f"n={n} r={r} ratio(eps)={[fmt(x,4) for x in ratios]} mu={fmt(mu_n(n),4)}")

# 10 --------------------------------------------------------------------
table("10. Maximal tetrahedron section (Thm 4.9): z*, sigma, M(z*)=3/sigma")
rng = random.Random(8)
for _ in range(6):
    cc = sorted(rng.sample(range(-5, 15), 4))
    z, sigma = tetra_max_section(cc)
    print(f"c={cc} z*={z} ({fmt(z,3)}) sigma={sigma} M(z*)={density(cc,z)} "
          f"in middle interval={cc[1] < z < cc[2]}")

# 11 --------------------------------------------------------------------
table("11. Cross-section body of regular tetrahedron = cube (Remark 4.10)")
V = [[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]
rng = random.Random(9)
err = 0.0
for _ in range(2000):
    w = [rng.gauss(0, 1) for _ in range(3)]
    nn = sqrt(sum(x * x for x in w))
    w = [x / nn for x in w]
    cc = sorted(sum(wi * xi for wi, xi in zip(w, v)) for v in V)
    if len(set(round(x, 9) for x in cc)) < 4:
        continue
    _, sigma = tetra_max_section([F(x).limit_denominator(10 ** 9) for x in cc])
    err = max(err, abs(8 / float(sigma) - 2 / max(abs(x) for x in w)))
print(f"max |max-section area - 2/||w||_inf| over 2000 directions: {err:.2e}")

# 12 --------------------------------------------------------------------
table("12. Which knot interval contains z*? (Prop 4.8, open flavour Sec 5)")
rng = random.Random(7)
for n in (3, 4, 5, 8, 12):
    cnt = Counter()
    for _ in range(300):
        cc = sorted(rng.random() * 2 for _ in range(n + 1))
        z = max_section_z(cc)
        cnt[sum(1 for x in cc if x < z) - 1] += 1
    print(f"n={n} interval index histogram {sorted(cnt.items())} "
          f"(intervals 0..{n-1})")
print("paper example c=(0,1,2,3,5,11): z*=",
      round(max_section_z([0, 1, 2, 3, 5, 11]), 6), "in (3,5)")

# 13 --------------------------------------------------------------------
table("13. Brunn concavity phi^(1/(n-1)) + unimodality (Prop 4.8)")
rng = random.Random(12)
viol = checks = 0
for _ in range(300):
    n = rng.randint(2, 7)
    cc = sorted(rng.uniform(-1, 2) for _ in range(n + 1))
    vals = [max(density_deboor(cc, cc[0] + (cc[-1] - cc[0]) * i / 60),
                0.0) ** (1 / (n - 1)) for i in range(61)]
    for i in range(1, 60):
        checks += 1
        if vals[i] + 1e-9 < (vals[i - 1] + vals[i + 1]) / 2:
            viol += 1
print(f"concavity violations {viol}/{checks}")

# 14 --------------------------------------------------------------------
table("14. Largest section vs largest facet, random simplices (Sec 5)")
rng = random.Random(13)
for n in (3, 4, 5):
    ratios = []
    for _ in range(12):
        V = random_simplex(n, rng, scale=4)
        ratio, _ = max_section_ratio_search(V, rng, tries=250)
        ratios.append(ratio)
    print(f"n={n} max={max(ratios):.4f} mean={sum(ratios)/len(ratios):.4f} "
          f"(theorem: <=1 for n=3,4; Walkup n=5 can exceed)")

# 15 --------------------------------------------------------------------
table("15. Order statistics (Sec 6.1) + regular central section (Ex 4.2)")
for a in ([F(1)], [F(1), F(1)], [F(1), F(-2), F(3), F(1, 2)]):
    cc = order_stat_nodes(a)
    print(f"a={[str(x) for x in a]} nodes={[str(x) for x in cc]} "
          f"E[L]={moment(cc,1)} Var={moment(cc,2)-moment(cc,1)**2}")
for n in range(2, 9):
    cc = [F(-2), F(2)] + [F(0)] * (n - 1)
    print(f"n={n} regular central M(0)={density(cc, F(0))} "
          f"Vol_{{n-1}}/Vol_n={2*density(cc, F(0))} (=n/a, a=2)")

print(f"\nTotal benchmark time: {time.time()-T0:.1f}s")
