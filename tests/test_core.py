import random
import unittest
from fractions import Fraction as F
from math import comb, sqrt

from simslice_lab.core import *


class TestSliceSection(unittest.TestCase):
    def test_slice_endpoints(self):
        c = [0, 1, 3, 6]
        self.assertEqual(slice_rel(c, F(-1)), 0)
        self.assertEqual(slice_rel(c, F(0)), 0)
        self.assertEqual(slice_rel(c, F(6)), 1)
        self.assertEqual(slice_rel(c, F(10)), 1)

    def test_slice_known_values(self):
        self.assertEqual(slice_rel([0, 1, 3], F(1, 2)), F(1, 12))
        self.assertEqual(slice_rel([0, 1, 3], F(2)), F(5, 6))
        self.assertEqual(density([0, 1, 3], F(1, 2)), F(1, 3))

    def test_slice_complement_symmetry(self):
        rng = random.Random(3)
        for _ in range(50):
            n = rng.randint(1, 6)
            c = [F(rng.randint(-5, 5), rng.randint(1, 3)) for _ in range(n + 1)]
            if len(set(c)) < 2:
                continue
            z = F(rng.randint(-5, 5), 2)
            self.assertEqual(slice_rel(c, z) + slice_rel([-x for x in c], -z), 1)

    def test_slab_additivity(self):
        c = [0, 2, 3, 7]
        self.assertEqual(slab_rel(c, F(1), F(5)),
                         slab_rel(c, F(1), F(3)) + slab_rel(c, F(3), F(5)))

    def test_density_integrates_to_one_and_moments(self):
        for c in ([0, 1, 3], [0, 0, 1, 1], [-2, 0, 0, 5, 5], [1, 2, 4, 8, 16]):
            self.assertEqual(moment(c, 0), 1)
            mean, var = mean_var(c)
            self.assertEqual(moment(c, 1), mean)
            self.assertEqual(moment(c, 2) - mean ** 2, var)

    def test_confluent_matches_distinct_limit(self):
        # repeated knots: confluent Hermite vs two-value beta closed form
        for r, s in [(2, 1), (2, 2), (3, 2), (1, 4)]:
            c = [F(0)] * r + [F(2)] * s
            for z in (F(1, 3), F(1), F(5, 3)):
                self.assertEqual(slice_rel(c, z), two_value_cdf(0, r, 2, s, z))
                self.assertEqual(density(c, z), two_value_density(0, r, 2, s, z))

    def test_beta_binomial_identity(self):
        for r in range(1, 6):
            for s in range(1, 6):
                for t in (F(1, 4), F(1, 2), F(3, 4)):
                    c = [F(0)] * r + [F(1)] * s
                    self.assertEqual(slice_rel(c, t), beta_cdf_binomial(r, s, t))

    def test_deboor_matches_exact(self):
        rng = random.Random(5)
        for _ in range(100):
            n = rng.randint(1, 7)
            c = sorted(F(rng.randint(0, 6), 2) for _ in range(n + 1))
            if c[0] == c[-1]:
                continue
            z = (c[0] + c[-1]) / 2
            if sum(1 for a in c if a == z) >= n and n >= 2:
                continue
            self.assertEqual(density_deboor(c, z), density(c, z))

    def test_signed_decomposition(self):
        for c in ([0, 1, 3], [0, 2, 3, 7], [-1, 0, 4, 5, 9]):
            for z in (F(1, 2), F(2), F(9, 2)):
                self.assertEqual(sum(signed_decomposition_terms(c, z)),
                                 slice_rel(c, z))

    def test_geometric_oracle_slice_section(self):
        rng = random.Random(11)
        for n in (2, 3, 4):
            for _ in range(8):
                V = random_simplex(n, rng)
                w = [rng.randint(-2, 3) for _ in range(n)]
                if all(x == 0 for x in w):
                    continue
                c = [sum(wi * xi for wi, xi in zip(w, v)) for v in V]
                if len(set(c)) < n + 1:
                    continue
                z = (min(c) + max(c)) / 2
                vol = float(simplex_volume_sq(V)) ** 0.5
                ratio = slice_volume_geom(V, w, float(z)) / vol
                self.assertAlmostEqual(ratio, float(slice_rel(c, z)), places=9)
                wnorm = sqrt(sum(x * x for x in w))
                sec = section_volume_geom(V, w, float(z))
                self.assertAlmostEqual(sec, vol * wnorm * float(density(c, z)),
                                       places=8)

    def test_section_is_derivative_of_slice(self):
        c = [0, 1, 3, 6]
        for z in (F(1, 2), F(2), F(9, 2)):
            h = F(1, 1000)
            approx = (slice_rel(c, z + h) - slice_rel(c, z - h)) / (2 * h)
            self.assertAlmostEqual(float(approx), float(density(c, z)), places=5)

    def test_density_support_and_positivity(self):
        c = [0, 1, 3, 6]
        self.assertEqual(density(c, F(-1)), 0)
        self.assertEqual(density(c, F(7)), 0)
        for i in range(1, 60):
            self.assertGreater(density(c, F(i, 10)), 0)

    def test_smoothness_at_knots(self):
        # knot of multiplicity m: M is C^{n-1-m}, jump in next derivative
        import math
        for c, m in [([0, 1, 2, 3], 1), ([0, 1, 1, 3], 2), ([0, 1, 1, 1, 3], 3)]:
            n = len(c) - 1
            knots = sorted(set(c))
            idx = knots.index(1)
            left = density_poly(c, knots[idx - 1], 1)
            right = density_poly(c, 1, knots[idx + 1])

            def deriv(coef, x, o):
                return sum(a * math.prod(range(p - o + 1, p + 1)) * x ** (p - o)
                           for p, a in enumerate(coef) if p >= o)

            for o in range(n - m):
                self.assertEqual(deriv(right, F(1), o), deriv(left, F(1), o))
            self.assertNotEqual(deriv(right, F(1), n - m),
                                deriv(left, F(1), n - m))


class TestMedial(unittest.TestCase):
    def test_area_vectors_sum_zero(self):
        rng = random.Random(2)
        for n in range(2, 7):
            V = random_simplex(n, rng)
            nk = area_vectors(V)
            for j in range(n):
                self.assertEqual(sum(v[j] for v in nk), 0)

    def test_yetter_identity(self):
        rng = random.Random(4)
        for n in range(2, 7):
            V = random_simplex(n, rng)
            sums, facet = yetter_sums(V)
            for r in range(1, n + 1):
                self.assertEqual(sums[r],
                                 F(comb(n - 1, r - 1) ** 3, 4 ** (n - 1)) * facet)

    def test_medial_r1_is_half_facet(self):
        rng = random.Random(6)
        for n in range(2, 6):
            V = random_simplex(n, rng)
            facets = facet_volumes_sq(V)
            for k in range(n + 1):
                # H_{ {k} } is homothetic facet opposite v_k, ratio 1/2
                self.assertEqual(medial_vol_sq(V, (k,)),
                                 facets[k] / 4 ** (n - 1))

    def test_medial_parallelogram_tetrahedron(self):
        # Yetter: area = 1/4 ||(v1-v0) x (v2-v3)||
        V = [[0, 0, 0], [3, 1, 0], [1, 4, 2], [0, 1, 5]]
        cross = generalized_cross([[V[1][j] - V[0][j] for j in range(3)],
                                   [V[2][j] - V[3][j] for j in range(3)]])
        # generalized_cross of 2 vectors in R^3 is -(u x v) or +(u x v);
        # squared length is what matters
        expect = sum(x * x for x in cross) / 16
        self.assertEqual(medial_vol_sq(V, (0, 1)), expect)

    def test_mu_values_and_closed_form(self):
        expect = {2: F(1, 2), 3: F(1), 4: F(3, 4), 5: F(9, 8), 6: F(15, 16)}
        for n, v in expect.items():
            self.assertEqual(mu_n(n), v)
        for n in range(2, 31):
            self.assertEqual(mu_n(n), mu_closed(n))
        # medial section can exceed every facet iff n=5 or n>=7
        for n in range(2, 21):
            self.assertEqual(mu_n(n) > 1, n == 5 or n >= 7)

    def test_mu_sharpness_construction(self):
        for n, r in [(3, 2), (5, 3), (7, 4)]:
            ratios = [medial_ratio(sharpness_simplex(n, r, eps),
                                   tuple(range(r)))
                      for eps in (F(1, 2), F(1, 10), F(1, 100))]
            self.assertLess(ratios[0], ratios[1])
            self.assertLess(ratios[1], ratios[2])
            self.assertLess(ratios[2], float(mu_n(n)))
            self.assertGreater(ratios[2], 0.94 * float(mu_n(n)))

    def test_medial_profile_beta(self):
        # sections parallel to medial hyperplane: profile (1-t)^{r-1} t^{s-1},
        # max at t=(s-1)/(n-1) (Remark 4.4); density form is two-value beta
        for r, s in [(2, 2), (2, 3), (3, 3)]:
            n = r + s - 1
            c = [F(0)] * r + [F(1)] * s
            tstar = F(s - 1, n - 1)
            self.assertGreaterEqual(density(c, tstar),
                                    density(c, tstar + F(1, 20)))
            self.assertGreaterEqual(density(c, tstar),
                                    density(c, tstar - F(1, 20)))


class TestMaximal(unittest.TestCase):
    def test_tetra_max_section(self):
        rng = random.Random(8)
        for _ in range(50):
            c = sorted(rng.sample(range(-5, 15), 4))
            zstar, sigma = tetra_max_section(c)
            self.assertLess(c[1], zstar)
            self.assertLess(zstar, c[2])
            self.assertEqual(density(c, zstar), F(3) / sigma)
            # equal products of distances (Remark after Theorem 4.9)
            self.assertEqual((zstar - c[0]) * (zstar - c[1]),
                             (c[2] - zstar) * (c[3] - zstar))

    def test_cross_section_body_regular_tetrahedron(self):
        V = [[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]
        rng = random.Random(9)
        for _ in range(200):
            w = [rng.gauss(0, 1) for _ in range(3)]
            norm = sqrt(sum(x * x for x in w))
            w = [x / norm for x in w]
            c = sorted(sum(wi * xi for wi, xi in zip(w, v)) for v in V)
            if len(set(round(x, 9) for x in c)) < 4:
                continue
            _, sigma = tetra_max_section([F(x).limit_denominator(10 ** 9)
                                          for x in c])
            area = 8 / float(sigma)  # 3 Vol_3 / sigma, Vol_3 = 8/3
            self.assertAlmostEqual(area, 2 / max(abs(x) for x in w), places=6)

    def test_prop48_example_and_critical_equation(self):
        c = [0, 1, 2, 3, 5, 11]
        z = max_section_z(c)
        self.assertAlmostEqual(z, 3.027, places=3)
        self.assertTrue(3 < z < 5)  # not in the middle knot interval
        self.assertGreater(critical_dd(c, F(2)), 0)
        self.assertLess(critical_dd(c, F(4)), 0)

    def test_zstar_middle_interval_n3(self):
        rng = random.Random(10)
        for _ in range(100):
            c = sorted(rng.sample(range(50), 4))
            z, _ = tetra_max_section(c)
            self.assertTrue(c[1] < z < c[2])

    def test_brunn_concavity(self):
        rng = random.Random(12)
        for _ in range(60):
            n = rng.randint(2, 7)
            c = sorted(rng.uniform(-1, 2) for _ in range(n + 1))
            vals = [max(density_deboor(c, c[0] + (c[-1] - c[0]) * i / 40),
                        0.0) ** (1 / (n - 1)) for i in range(41)]
            for i in range(1, 40):
                self.assertGreaterEqual(vals[i] + 1e-9,
                                        (vals[i - 1] + vals[i + 1]) / 2)

    def test_regular_simplex_central_section(self):
        # Example 4.2: c = (-b, b, 0, ..., 0), M(0) = n/(2b) = n/a^2... 
        # with ||w|| = a and b = a^2/2: ratio Vol_{n-1}/Vol_n = n/a.
        for n in range(2, 8):
            b = F(2)  # a = 2
            c = [-b, b] + [F(0)] * (n - 1)
            self.assertEqual(density(c, F(0)), F(n, 2) / b)
            # ratio = ||w|| M(0) = 2 * n/4 = n/2 = n/a
            self.assertEqual(2 * density(c, F(0)), F(n, 2))


class TestApplications(unittest.TestCase):
    def test_order_statistics_nodes_and_moments(self):
        a = [F(1), F(-2), F(3), F(1, 2)]
        c = order_stat_nodes(a)
        self.assertEqual(c, [F(5, 2), F(3, 2), F(7, 2), F(1, 2), F(0)])
        self.assertEqual(moment(c, 1), F(8, 5))
        self.assertEqual(moment(c, 2) - moment(c, 1) ** 2, F(41, 150))

    def test_order_stat_single(self):
        # L = U_{1:1}: c = (1, 0), uniform density
        c = order_stat_nodes([F(1)])
        self.assertEqual(density(c, F(1, 3)), 1)
        self.assertEqual(slice_rel(c, F(1, 3)), F(1, 3))

    def test_prop21(self):
        A = [[-1, 1, 0, 0], [-1, 0, 1, 0], [-1, 0, 0, 1], [0, -1, -1, -1]]
        out = prop21_volume(A)
        self.assertIsNotNone(out)
        vertices, vol_sq = out
        self.assertEqual(vol_sq, simplex_volume_sq(vertices))
        # a non-simplex: parallel facets
        self.assertIsNone(prop21_volume([[0, 1, 0], [0, -1, 0], [-1, 0, 1]]))

    def test_numerical_stability_equally_spaced(self):
        # Remark 3.3(b)/6.2: naive sum cancels, de Boor stays exact
        for n in (30, 50):
            c = [F(i, n) for i in range(n + 1)]
            exact = float(density(c, F(1, 2)))
            cf = [float(x) for x in c]
            err_naive = abs(density_float(cf, 0.5) - exact)
            err_deboor = abs(density_deboor(cf, 0.5) - exact)
            self.assertLess(err_deboor, 1e-12)
            self.assertGreater(err_naive, 100 * max(err_deboor, 1e-15))

    def test_max_section_below_facet_n3_n4_random(self):
        rng = random.Random(13)
        for n in (3, 4):
            for _ in range(6):
                V = random_simplex(n, rng, scale=4)
                ratio, _ = max_section_ratio_search(V, rng, tries=200)
                self.assertLessEqual(ratio, 1.0 + 1e-9)


if __name__ == "__main__":
    unittest.main()
