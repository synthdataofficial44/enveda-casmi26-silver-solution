"""How we chose the two final submissions: a rough simulation of the private leaderboard (run on Dec 15, ~01:00 Istanbul).

A rough model with ASSUMED inputs, not a measurement. It asks, for five pairs of our submissions: how often does the
better of the two end inside silver (top 5 % of teams) or inside a medal (top 10 %) on the private leaderboard?

Model
- Scores are private advantages over the plain public 0.531 notebook (= 0).
- Our steps: I = Iter17, K = our k1lock step, W = the W3 rank-1 unlock. Each is normal; its mean is set so that the
  chance it helps on private is pI / pK / pW. I and K have sd 0.0025. W has sd 0.006: it changes rank 1 on many lists,
  so it can move the private score a lot either way. On our two stacks W acts as W + d (sd 0.0015, correlated 0.5).
- Other teams, from the public board read on Dec 14-15: ~100 teams with their own pipelines (carry 0.7 of their
  public advantage + noise), teams that were above the public copies before Dec 10 (carry 0.5), "changed copies" of the
  public notebooks (Iter17 level + 0.3 x their public gain + noise; a share of them carry W3 too), and exact-copy blocks:
  850 copies of the Iter17 notebook (at I), 500 of the plain notebook (at 0), 400 of the W3 notebook (at W) and 100 of
  Iter17 + W3 (at I + W).
- Rank = 1 + number of teams and copy blocks above. Silver = rank <= 5 % of 7,415 teams, bronze = rank <= 10 %.

Usage: python3 simulate_final_pairs.py [output.csv]      (numpy, pandas; fixed seed, about 20 s)
"""
import sys
from statistics import NormalDist

import numpy as np
import pandas as pd

mean_for = lambda p, sd: NormalDist().inv_cdf(p) * sd
N_TOTAL = 7415; SILVER = int(0.05 * N_TOTAL); BRONZE = int(0.10 * N_TOTAL)
P_PUB, I_PUB = 0.5315, 0.5328
N_REAL, OLD_NEAR, OLD_HEAD = 100, 160, 86
NEW_LV = np.array([0.5335, 0.5345, 0.5355, 0.5365, 0.5375, 0.5385, 0.5395, 0.5405, 0.5415, 0.5425])
NEW_CT = np.array([48, 30, 57, 21, 23, 20, 28, 19, 17, 3]); NEW_HEAD = 184
old_blocks = np.array([36, 57, 187])
PAIRS = {'A v166e+v157e': ('IK', 'K'), 'B v174e+v157e': ('IKW', 'K'), 'C v174e+v166e': ('IKW', 'IK'),
         'D v174e+v175e (auto)': ('IKW', 'KW'), 'E v175e+v166e': ('KW', 'IK')}


def run(n=20000, seed=20261215, pI=0.5, pK=0.6, sd_s=0.0025, pW=0.55, sd_w=0.006, sd_d=0.0015, N_W=400, N_IW=100,
        now_extra=150, grow=30, fw_old=0.25, fw_new=0.5, N_tie=850, N_plain=500, sd_t=0.0025):
    rng = np.random.default_rng(seed)
    I = rng.normal(mean_for(pI, sd_s), sd_s, n); K = rng.normal(mean_for(pK, sd_s), sd_s, n)
    W = rng.normal(mean_for(pW, sd_w), sd_w, n)
    d = rng.multivariate_normal([0, 0], sd_d**2 * np.array([[1, .5], [.5, 1]]), n); W1, W2 = W + d[:, 0], W + d[:, 1]
    real_pub = rng.choice([0.5405, 0.5415, 0.5435, 0.5455, 0.5495, 0.555, 0.565], N_REAL, p=[.15, .11, .2, .15, .2, .12, .07])
    adv_real = 0.7 * (real_pub - P_PUB)[None, :] + rng.normal(0, 0.004, (n, N_REAL))
    old_pub = np.concatenate([rng.choice([0.5335, 0.5345, 0.5355, 0.5365, 0.5375, 0.5385, 0.5395], OLD_NEAR, p=[.24, .2, .32, .07, .09, .04, .04]), np.full(OLD_HEAD, 0.5328)])
    adv_old = 0.5 * (old_pub - P_PUB)[None, :] + rng.normal(0, 0.003, (n, old_pub.size))
    near_p = NEW_CT / NEW_CT.sum()
    n_old = NEW_CT.sum() + NEW_HEAD + now_extra
    pub_old = np.concatenate([np.repeat(NEW_LV, NEW_CT), np.full(NEW_HEAD, I_PUB), rng.choice(NEW_LV, now_extra, p=near_p)])
    g_pub = np.concatenate([pub_old, rng.choice(NEW_LV, grow, p=near_p)]); m = g_pub.size
    hasW = np.concatenate([rng.random(n_old) < fw_old, rng.random(grow) < fw_new])
    e1 = rng.normal(0, sd_t, (n, m)); e2 = 0.5 * e1 + np.sqrt(0.75) * rng.normal(0, sd_t, (n, m)); two = rng.random(m) < 0.5
    gain = 0.3 * (g_pub - I_PUB)[None, :] * (~hasW)[None, :]
    dev = np.where(two[None, :], np.maximum(e1, e2) + gain, np.maximum(e1 + gain, 0.0))
    adv_new = I[:, None] + dev + np.where(hasW[None, :], W[:, None], 0.0)
    S = rng.normal(0.0027, 0.004, n); N12 = rng.normal(0.0007, sd_s, n); E = rng.normal(0.0015, 0.003, n)
    blk = np.stack([-S, -(S + N12), -(S + N12 + E)], axis=1)
    val = {'K': K, 'IK': I + K, 'IKW': I + K + W1, 'KW': K + W2}

    def rank_of(s):
        r = 1 + (adv_real > s[:, None]).sum(1) + (adv_old > s[:, None]).sum(1) + (adv_new > s[:, None]).sum(1)
        r += ((blk > s[:, None]) * old_blocks[None, :]).sum(1)
        r += np.where(I > s, N_tie, 0) + np.where(0 > s, N_plain, 0) + np.where(W > s, N_W, 0) + np.where(I + W > s, N_IW, 0)
        return r
    out = {}
    for name, (a, b) in PAIRS.items():
        r = rank_of(np.maximum(val[a], val[b]))
        out[name] = dict(silver=(r <= SILVER).mean(), medal=(r <= BRONZE).mean(), median_rank=np.median(r),
                         p10=np.percentile(r, 10), p90=np.percentile(r, 90))
    return out


CASES = [('base', {}), ('W3 copies 150', dict(N_W=150)), ('W3 copies 800', dict(N_W=800)),
         ('W3 chance 0.45', dict(pW=0.45)), ('W3 chance 0.65', dict(pW=0.65)), ('W3 spread 0.003', dict(sd_w=0.003)),
         ('W3 spread 0.009', dict(sd_w=0.009)), ('no changed copy uses W3', dict(fw_old=0.0, fw_new=0.0)),
         ('half of changed copies use W3', dict(fw_old=0.5, fw_new=0.7)),
         ('Iter17+W3 copies 400', dict(N_IW=400)), ('k1 chance 0.5', dict(pK=0.5)), ('k1 chance 0.7', dict(pK=0.7)),
         ('Iter17 chance 0.4', dict(pI=0.4)), ('Iter17 chance 0.6', dict(pI=0.6)), ('W3 on our stack differs more (0.003)', dict(sd_d=0.003))]

if __name__ == '__main__':
    out_csv = sys.argv[1] if len(sys.argv) > 1 else 'final_pairs_simulation.csv'
    rows = []
    for label, kw in CASES:
        for k, v in run(**kw).items():
            rows.append(dict(case=label, pair=k, **{x: round(float(y), 3) for x, y in v.items()}))
    df = pd.DataFrame(rows); df.to_csv(out_csv, index=False)
    order = list(PAIRS); pd.set_option('display.width', 250)
    for col in ('silver', 'medal'):
        print('\nP(%s)' % col)
        print(df.pivot(index='case', columns='pair', values=col)[order].loc[[c for c, _ in CASES]].round(2).to_string())
