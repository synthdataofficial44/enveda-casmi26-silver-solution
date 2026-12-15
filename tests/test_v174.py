"""Flow test of the v174e / v175e unlock cell ("W3" rule) on a stub world.

The cell is taken from the built notebooks and executed as it stands (only its working folder is pointed at a temp folder).
gl_fuse.rerank_multi is a stub with the semantics the e160 cell relies on: candidates of one formula are re-ordered among their
own places by z(prior) + sum_k lam_k z_k (unscored members z = 0; a scorer needs >= min_covered scored members), other places stay.
In a two-member group this gives the documented threshold: the challenger wins iff its weighted share > (1 + 1/W)/2.
"""
import collections, io, json, os, sys, tempfile, time, types, contextlib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'builders'))
import pandas as pd  # noqa: E402
from nbinfo import src  # noqa: E402
from rdkit import Chem  # noqa: E402

MARK = '# ===== ours (v174e): RANK-1 UNLOCK W = 3'
NB = {n: json.load(open(os.path.join(ROOT, 'build', 'casmi26-%s.ipynb' % n), encoding='utf-8'))
      for n in ('v174e-nr1-k1lock-it17-u3', 'v175e-nr1-k1lock-u3')}


def cell_of(nb):
    cs = [src(c) for c in nb['cells'] if c['cell_type'] == 'code' and src(c).startswith(MARK)]
    assert len(cs) == 1
    return cs[0]


CELL = cell_of(NB['v174e-nr1-k1lock-it17-u3'])
assert CELL == cell_of(NB['v175e-nr1-k1lock-u3'])


def _z(vals):
    mu = sum(vals) / len(vals)
    sd = (sum((x - mu) ** 2 for x in vals) / len(vals)) ** 0.5
    return [0.0 if sd == 0 else (x - mu) / sd for x in vals]


def make_fuse(fail=False):
    m = types.ModuleType('gl_fuse')
    m.CALLS = []

    def rerank_multi(cands, _x, base, fms, sdicts, lams, top_n=25, min_covered=2):
        if fail:
            raise RuntimeError('stub fusion failure')
        m.CALLS.append(list(lams))
        order = list(range(len(cands)))
        groups = collections.defaultdict(list)
        for i, f in enumerate(fms):
            groups[f].append(i)
        for f, idx in groups.items():
            if not f or len(idx) < 2:
                continue
            fused = _z([base[i] for i in idx])
            for d, lam in zip(sdicts, lams):
                vals = [d.get(cands[i]) for i in idx]
                cov = [v for v in vals if v is not None]
                if len(cov) < min_covered:
                    continue
                mu = sum(cov) / len(cov)
                sd = (sum((x - mu) ** 2 for x in cov) / len(cov)) ** 0.5
                zz = [0.0 if (v is None or sd == 0) else (v - mu) / sd for v in vals]
                fused = [a + lam * b for a, b in zip(fused, zz)]
            ranked = [idx[k] for k in sorted(range(len(idx)), key=lambda k: (-fused[k], k))]
            for slot, s in zip(idx, ranked):
                order[slot] = s
        return order[:top_n]
    m.rerank_multi = rerank_multi
    return m


# candidates: isomer pairs of C3H8O / C4H10O / C2H6O..., others of distinct formulas
P = 'CCCO'          # propan-1-ol      C3H8O
P2 = 'CC(C)O'       # propan-2-ol      C3H8O
P3 = 'COCC'         # methoxyethane    C3H8O
B1 = 'CCCCO'        # butan-1-ol       C4H10O
B2 = 'CCOCC'        # diethyl ether    C4H10O
E1 = 'CCO'          # ethanol          C2H6O
E2 = 'COC'          # dimethyl ether   C2H6O
E1b = 'OCC'         # ethanol again, written differently (same InChIKey)
X = ['c1ccccc1', 'CC(=O)O', 'CCN', 'CCCl', 'O=CO', 'CC#N', 'CCS']   # other formulas


def world(tmp):
    lists = {
        'm1': [P, X[0], P2, X[1], X[2]],      # ICE+GL scored; ICE, GL, V10 prefer P2 (0.72) -> fires
        'm2': [P, X[0], P2, X[1]],            # ICE, GL, V9 prefer P2 (0.60) -> leader kept
        'm3': [P, P2, X[1]],                  # library match 0.90 -> guarded (would fire)
        'm4': [B1, X[0], B2],                 # weak group -> skipped (would fire)
        'm5': [X[3], X[0], P],                # leader has no isomer in the list
        'm6': [E1, E1b, X[1]],                # the only isomer is the same molecule -> not eligible
        'm7': [P, P2],                        # no member scores
        'm8': [E1, X[4], X[5], E2, X[6]],     # four neural only: V10 + V9 prefer E2 (0.70) -> fires from rank 4
        'm9': [P, P, P2],                     # duplicate
        'm10': [P, P2, P3, X[0]],             # three isomers; all six prefer P3 -> fires from rank 3
    }
    sub = pd.DataFrame(dict(molecule_id=list(lists), smiles=[';'.join(v) for v in lists.values()]))
    sub.to_csv(os.path.join(tmp, 'submission.csv'), index=False)
    lm = {'m1': 0.20, 'm2': 0.10, 'm3': 0.90, 'm4': 0.30, 'm8': 0.824}
    pd.DataFrame(dict(molecule_id=list(lm), library_max=list(lm.values()))).to_parquet(os.path.join(tmp, 'frozen_candidate_evidence.parquet'))

    def sc(pref, other, members):
        return {s: (1.0 if s == pref else 0.0) for s in members}
    ice, gl, v10, v9, cp, v11 = {}, {}, {}, {}, {}, {}
    # m1: ICE, GL, V10 for P2; V9, CP, V11 for P
    for d, w in ((ice, P2), (gl, P2), (v10, P2), (v9, P), (cp, P), (v11, P)):
        d['m1'] = sc(w, None, [P, P2])
    # m2: ICE, GL, V9 for P2 (0.60); V10, CP, V11 for P
    for d, w in ((ice, P2), (gl, P2), (v9, P2), (v10, P), (cp, P), (v11, P)):
        d['m2'] = sc(w, None, [P, P2])
    for d in (ice, gl, v10, v9, cp, v11):
        d['m3'] = sc(P2, None, [P, P2])
        d['m4'] = sc(B2, None, [B1, B2])
        d['m6'] = sc(E1b, None, [E1, E1b])
        d['m10'] = {P: 0.0, P2: 0.5, P3: 1.0}
    ice['m5'] = {X[3]: 1.0, P: 0.0}
    # m8: no ICE/GL; V10, V9 for E2 (0.70), CP, V11 for E1
    for d, w in ((v10, E2), (v9, E2), (cp, E1), (v11, E1)):
        d['m8'] = sc(w, None, [E1, E2])
    ice['m8'], gl['m8'] = {E1: None, E2: None}, {}
    S = dict(_audit=dict(status='applied'), _ice_out=ice, _gl_out=gl, _v10_out=v10, _v9_out=v9, _cp_out=cp, _v11_out=v11)
    return lists, S


def run_cell(rerun, S='default', fuse=None, nb_t0=None, cell=CELL):
    tmp = tempfile.mkdtemp(prefix='v174_')
    lists, S0 = world(tmp)
    g = dict(IS_RERUN=rerun, NB_T0=time.time() - 3600 if nb_t0 is None else nb_t0,
             _weak_group=lambda work: {'m4'})
    if S != 'missing':
        g['_C2_E160_STATE'] = S0 if S == 'default' else S
    fz = fuse or make_fuse()
    sys.modules['gl_fuse'] = fz
    before = open(os.path.join(tmp, 'submission.csv'), 'rb').read()
    code = cell.replace("def _u3_run(work='/kaggle/working', g=None):", "def _u3_run(work=%r, g=None):" % tmp)
    assert code != cell
    out, err = io.StringIO(), None
    try:
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            exec(compile(code, 'u3cell', 'exec'), g)
    except Exception as e:      # noqa: BLE001
        err = e
    after = open(os.path.join(tmp, 'submission.csv'), 'rb').read()
    res = pd.read_csv(os.path.join(tmp, 'submission.csv'), dtype=str, keep_default_na=False)
    return dict(tmp=tmp, lists=lists, before=before, after=after, res=dict(zip(res.molecule_id, res.smiles)),
                out=out.getvalue(), err=err, fuse=fz, g=g)


def audit_of(r):
    return json.load(open(os.path.join(r['tmp'], 'u3_audit.json')))


def check_threshold():
    """The documented threshold on the stub: share 0.70 flips at W = 3, 0.60 does not; at W = 1 nothing flips in 2-member groups."""
    f = make_fuse()
    for share, w, flips in ((0.72, 3.0, True), (0.60, 3.0, False), (0.70, 1.0, False), (0.85, 1.5, True), (0.80, 1.5, False)):
        order = f.rerank_multi(['a', 'b'], None, [1.0, 0.5], ['F', 'F'], [{'a': 0.0, 'b': 1.0}, {'a': 1.0, 'b': 0.0}],
                               [w * share, w * (1 - share)], top_n=2, min_covered=2)
        assert (order[0] == 1) == flips, (share, w, order)


def main():
    check_threshold()
    k = lambda s: Chem.MolToInchiKey(Chem.MolFromSmiles(s))[:14]
    assert k(E1) == k(E1b) and k(P) != k(P2) != k(P3) and k(E1) != k(E2)

    # ---- scoring rerun: guards on -------------------------------------------------------------------------------------
    r = run_cell(True)
    assert r['err'] is None, r['err']
    a = audit_of(r)
    L = r['lists']
    exp = dict(L)
    exp['m1'] = [P2, P, X[0], X[1], X[2]]
    exp['m8'] = [E2, E1, X[4], X[5], X[6]]
    exp['m10'] = [P3, P, P2, X[0]]
    for m in L:
        assert r['res'][m] == ';'.join(exp[m]), (m, r['res'][m])
    assert a['changed'] == 3 and a['rerun'] is True and a['lib_guard'] == 0.825 and a['skip_weak'] is True
    st = a['stats']
    assert st == {'fired': 3, 'leader_kept': 1, 'lib_guarded': 1, 'weak_skipped': 1, 'no_isomer': 1, 'not_eligible': 1,
                  'unscored': 1, 'short_or_dup': 1}, st
    assert a['from_rank'] == {'3': 2, '4': 1} or a['from_rank'] == {3: 2, 4: 1}, a['from_rank']
    assert {f['mid'] for f in a['fired']} == {'m1', 'm8', 'm10'}
    pre = pd.read_csv(os.path.join(r['tmp'], 'submission_pre_u3.csv'), dtype=str, keep_default_na=False)
    assert ';'.join(L['m1']) == dict(zip(pre.molecule_id, pre.smiles))['m1']
    assert '[u3] applied:' in r['out']
    # the scorer block is scaled by 3: weights of the 6-, 5- and 4-scorer branches
    lams = [tuple(round(x, 6) for x in c) for c in r['fuse'].CALLS]
    assert (0.75, 0.75, 0.66, 0.3, 0.3, 0.24) in lams and (1.44, 0.66, 0.48, 0.42) in lams, lams
    for m in L:       # candidates kept, list lengths kept
        assert sorted(r['res'][m].split(';')) == sorted(L[m])

    # ---- commit run: dry run with guards off, submission.csv byte-identical -----------------------------------------------
    c = run_cell(False)
    assert c['err'] is None, c['err']
    assert c['after'] == c['before']
    ca = audit_of(c)
    assert ca['rerun'] is False and ca['lib_guard'] is None and ca['skip_weak'] is False
    assert {f['mid'] for f in ca['fired']} == {'m1', 'm3', 'm4', 'm8', 'm10'}, ca['fired']
    chk = pd.read_csv(os.path.join(c['tmp'], 'u3_commit_check.csv'), dtype=str, keep_default_na=False)
    chk = dict(zip(chk.molecule_id, chk.smiles))
    assert chk['m3'] == ';'.join([P2, P, X[1]]) and chk['m4'] == ';'.join([B2, B1, X[0]])
    assert '[u3] commit dry run, guards off (submission.csv unchanged):' in c['out']

    # ---- failures ---------------------------------------------------------------------------------------------------------
    f = run_cell(True, fuse=make_fuse(fail=True))           # rerun: fusion error -> list kept
    assert f['err'] is None and f['after'] == f['before'] and 'failed in the scoring rerun: submission.csv kept' in f['out']
    f = run_cell(False, fuse=make_fuse(fail=True))          # commit: fusion error -> the run stops
    assert isinstance(f['err'], RuntimeError) and f['after'] == f['before']
    f = run_cell(True, S='missing')                         # rerun: no e160 state -> kept
    assert f['err'] is None and f['after'] == f['before'] and 'e160 state missing or not applied' in f['out']
    f = run_cell(True, S=dict(_audit=dict(status='error: x')))
    assert f['err'] is None and f['after'] == f['before'] and 'e160 state missing or not applied' in f['out']
    f = run_cell(False, S='missing')                        # commit: no e160 state -> the run stops
    assert isinstance(f['err'], RuntimeError) and f['after'] == f['before']
    f = run_cell(True, nb_t0=time.time() - 8.85 * 3600)     # rerun: session past 8.80 h -> kept
    assert f['err'] is None and f['after'] == f['before'] and 'session past 8.80 h' in f['out']
    f = run_cell(True, nb_t0=time.time() - 8.95 * 3600 + 3600 * 0.2)   # 8.75 h: starts, finishes well before 8.90 h
    assert f['err'] is None and f['after'] != f['before']
    f = run_cell(True, cell=CELL.replace('U3_ON = True', 'U3_ON = False'))
    assert f['err'] is None and f['after'] == f['before'] and f['out'] == ''
    g = run_cell(True, cell=CELL.replace("weak = set(str(m) for m in g['_weak_group'](work))", "weak = set(str(m) for m in g['_no_such_helper'](work))"))
    assert g['err'] is None and g['after'] == g['before'] and 'failed in the scoring rerun' in g['out']

    # ---- the cell sits right before STRAT, after the weak helper, in both notebooks ------------------------------------------
    for n, nb in NB.items():
        cs = [src(c) for c in nb['cells']]
        i = [j for j, s in enumerate(cs) if s.startswith(MARK)][0]
        assert cs[i - 1].startswith('# ===== Ours: the weak group (helper)') and cs[i + 1].startswith('# ===== Ours (STRAT)'), n
        assert cs[i - 2].startswith('# ours (v157e): this stored cell was unpacked'), n
    print('test_v174: PASS (rerun: 3 fired of 10, guards and skips as expected; commit: dry run, file unchanged; '
          'failures keep the list in the rerun and stop the commit run)')


if __name__ == '__main__':
    main()
