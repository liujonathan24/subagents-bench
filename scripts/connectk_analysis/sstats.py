"""Mann-Whitney U (two-sided, normal approximation with tie and continuity correction, as scipy's asymptotic method)
and Spearman rho (t approximation), with no scipy."""
import math

def _ranks(xs):
    order = sorted(range(len(xs)), key=lambda i: xs[i]); r = [0.0] * len(xs); i = 0
    while i < len(xs):
        j = i
        while j + 1 < len(xs) and xs[order[j + 1]] == xs[order[i]]: j += 1
        for k in range(i, j + 1): r[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return r

def _norm_sf(z): return 0.5 * math.erfc(z / math.sqrt(2))

def mannwhitney_p(a, b):
    n1, n2 = len(a), len(b); r = _ranks(list(a) + list(b)); n = n1 + n2
    u1 = sum(r[:n1]) - n1 * (n1 + 1) / 2; mu = n1 * n2 / 2
    counts = {}
    for x in list(a) + list(b): counts[x] = counts.get(x, 0) + 1
    tie = sum(t ** 3 - t for t in counts.values())
    sd = math.sqrt(n1 * n2 / 12 * ((n + 1) - tie / (n * (n - 1))))
    if sd == 0: return 1.0
    z = (abs(u1 - mu) - 0.5) / sd
    return min(1.0, 2 * _norm_sf(z))

def _t_sf(t, df):  # two-sided p from Student t via the regularized incomplete beta (continued fraction)
    x = df / (df + t * t)
    def betacf(a, b, x):
        qab, qap, qam = a + b, a + 1, a - 1; c, d = 1.0, 1 - qab * x / qap; d = 1 / (d if abs(d) > 1e-30 else 1e-30); h = d
        for m in range(1, 200):
            m2 = 2 * m; aa = m * (b - m) * x / ((qam + m2) * (a + m2))
            d = 1 + aa * d; d = 1 / (d if abs(d) > 1e-30 else 1e-30); c = 1 + aa / c; h *= d * c
            aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
            d = 1 + aa * d; d = 1 / (d if abs(d) > 1e-30 else 1e-30); c = 1 + aa / c; de = d * c; h *= de
            if abs(de - 1) < 1e-12: break
        return h
    a, b = df / 2, 0.5
    bt = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1 - x)) if 0 < x < 1 else 0
    return bt * betacf(a, b, x) / a if x < (a + 1) / (a + b + 2) else 1 - bt * betacf(b, a, 1 - x) / b

def spearman(x, y):
    rx, ry = _ranks(x), _ranks(y); n = len(x)
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    rho = num / den if den else 0.0
    if abs(rho) >= 1 or n < 3: return rho, 0.0
    t = rho * math.sqrt((n - 2) / (1 - rho * rho))
    return rho, _t_sf(abs(t), n - 2)
