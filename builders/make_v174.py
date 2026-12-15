"""v174e-nr1-k1lock-it17-u3 and v175e-nr1-k1lock-u3: the public "W3" rule on our two final picks.

The rule (khangtruong, GitHub khangtruong-ui/enveda-casmi-2026, Phase 8 "submission_6" = Kaggle version V11: public 0.531 -> 0.535,
Dec 10; cosmorin, Kaggle discussions 767847 / 767910, Dec 14: the same rule reimplemented on the public stack, 0.535):
after the e160 cell, run the six-scorer same-formula fusion once more over the whole top 25 with the scorer weights x 3. If an
isomer of the leader (same formula, another InChIKey-14) comes out first, it takes rank 1 and the old leader rank 2; nothing else
moves. Lists with a library match >= 0.825 and the STRAT weak group are skipped. In a two-isomer group the rank prior's z is +-1,
so a flip needs more than (1 + 1/W)/2 of the weighted scorers: 67 % at W = 3.

The repository has no licence, so its code is used as a description only: the cell below is our own code. The cell sits where
the author put it: after the weak-group helper, before STRAT and the neural swap.

v174e = v168e-nr1-k1lock-it17b (= v166e, public 0.534, with the Iter17 calling cell version 2: the same scoring rerun) + the cell.
v175e = v157e-nr1-k1lock (public 0.532) + the cell.
"""
import os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import make_v150 as M0  # noqa: E402
import make_v152 as M2  # noqa: E402
import make_v157 as M7  # noqa: E402
import make_v165 as M5  # noqa: E402
import make_v167 as M67  # noqa: E402
from nbinfo import src  # noqa: E402

B = M0.BASES['h1n1']
U3_MARK = '# ===== ours (v174e): RANK-1 UNLOCK W = 3 of the six-scorer same-formula fusion (the public "W3" rule) ====='
U3_CELL = U3_MARK + r'''
# Idea: khangtruong (GitHub khangtruong-ui/enveda-casmi-2026, Phase 8 "submission_6": public 0.531 -> 0.535) and cosmorin (Kaggle
# discussions 767847 / 767910: the same rule reimplemented, 0.535). This cell is our own code for that rule.
# The e160 cell above fuses each list's same-formula candidates with ICEBERG, GLACIER, V10, V9, V7-CrossPhys and V11 under a
# 1/rank prior and keeps rank 1. This cell runs that fusion once more (GLACIER's gl_fuse.rerank_multi, the e160 cell's cached
# member scores and its per-branch weights; nothing is re-simulated) with the scorer weights multiplied by U3_W. If an isomer
# of the leader (same formula, another InChIKey-14) comes out first, it takes rank 1 and the old leader rank 2; every other
# rank keeps its order. In a two-isomer group the prior's z is +-1, so a flip needs more than (1 + 1/W)/2 of the weighted
# scorers: 67 pct at W = 3. Skipped: lists with a library match >= U3_LIB_GUARD, and the STRAT weak group.
# Commit run: a dry run with both guards off (the visible lists are library-matched), submission.csv untouched, any code
# error stops the run. Scoring rerun: guards on; an error, a missing e160 state or a late session keeps submission.csv.
U3_ON = True
U3_W = 3.0
U3_LIB_GUARD = 0.825
U3_SKIP_WEAK = True
U3_START_MAX_H = 8.80
U3_ABORT_H = 8.90
_U3_LAMS_6 = (0.25, 0.25, 0.22, 0.10, 0.10, 0.08)      # ICE, GL, V10, V9, CP, V11: the e160 cell's weights
_U3_LAMS_5 = (0.34, 0.26, 0.14, 0.14, 0.12)            # ICE or GL, V10, V9, CP, V11
_U3_LAMS_4 = (0.48, 0.22, 0.16, 0.14)                  # V10, V9, CP, V11


def _u3_decide(sub, S, lm, weak, W, lib_guard, deadline, fuse):
    """One entry per list whose fused leader at scorer weight W is another isomer of the leader: mid -> (leader, challenger, rank)."""
    import collections, time
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdMolDescriptors
    from rdkit.Chem.MolStandardize import rdMolStandardize
    RDLogger.DisableLog('rdApp.*')
    taut = rdMolStandardize.TautomerEnumerator()
    fcache, kcache = {}, {}

    def formula(s):
        if s not in fcache:
            m = Chem.MolFromSmiles(s) if s else None
            fcache[s] = rdMolDescriptors.CalcMolFormula(m) if m is not None else ''
        return fcache[s]

    def key(s):                      # InChIKey-14 of the canonical tautomer (plain InChIKey-14 if that fails)
        if s not in kcache:
            k, m = None, (Chem.MolFromSmiles(s) if s else None)
            if m is not None:
                for f in (lambda x: taut.Canonicalize(x), lambda x: x):
                    try:
                        k = Chem.MolToInchiKey(f(m))[:14] or None
                    except Exception:
                        k = None
                    if k:
                        break
            kcache[s] = k
        return kcache[s]

    ice, gl = S.get('_ice_out') or {}, S.get('_gl_out') or {}
    neural = [S.get(n) or {} for n in ('_v10_out', '_v9_out', '_cp_out', '_v11_out')]
    st, fires = collections.Counter(), {}
    for mid, x in zip(sub.molecule_id.astype(str), sub.smiles):
        if time.time() > deadline:
            raise TimeoutError('u3: session past U3_ABORT_H')
        top = [t for t in x.split(';') if t][:25]
        if len(top) < 2 or len(set(top)) != len(top):
            st['short_or_dup'] += 1
            continue
        if lib_guard is not None and lm.get(mid, 0.0) >= lib_guard:
            st['lib_guarded'] += 1
            continue
        if mid in weak:
            st['weak_skipped'] += 1
            continue
        di, dg = ice.get(mid) or {}, gl.get(mid) or {}
        hi, hg = any(v is not None for v in di.values()), any(v is not None for v in dg.values())
        n4 = [d.get(mid) or {} for d in neural]
        if hi and hg:
            sd, lams = [di, dg] + n4, _U3_LAMS_6
        elif hi or hg:
            sd, lams = [di if hi else dg] + n4, _U3_LAMS_5
        else:
            sd, lams = n4, _U3_LAMS_4
        if not any(sd):
            st['unscored'] += 1
            continue
        fms = [formula(s) for s in top]
        if not fms[0] or fms[0] not in fms[1:]:
            st['no_isomer'] += 1
            continue
        order = [int(i) for i in fuse.rerank_multi(top, None, [1.0 / (i + 1) for i in range(len(top))], fms, sd,
                                                   [W * l for l in lams], top_n=len(top), min_covered=2)]
        if sorted(order) != list(range(len(top))):
            raise ValueError('u3: the fusion order is not a permutation of the top %d' % len(top))
        j = order[0]
        if j == 0:
            st['leader_kept'] += 1
            continue
        kl, kc = key(top[0]), key(top[j])
        if fms[j] != fms[0] or kl is None or kc is None or kl == kc:
            st['not_eligible'] += 1
            continue
        st['fired'] += 1
        fires[mid] = (top[0], top[j], j + 1)
    return fires, st


def _u3_apply(sub, fires):
    import collections

    def swap(m, x):
        if m not in fires:
            return x
        L = [t for t in x.split(';') if t]
        lead, chal, _ = fires[m]
        assert L[0] == lead and chal in L[1:25], m
        return ';'.join([chal, lead] + [t for t in L[1:] if t != chal])

    res = sub.assign(smiles=[swap(str(m), x) for m, x in zip(sub.molecule_id, sub.smiles)])
    assert len(res) == len(sub) and (res.molecule_id == sub.molecule_id).all()
    for a, b in zip(sub.smiles, res.smiles):
        assert collections.Counter(t for t in a.split(';') if t) == collections.Counter(t for t in b.split(';') if t)
    return res


def _u3_run(work='/kaggle/working', g=None):
    import collections, json, os, sys, time
    import pandas as pd
    g = globals() if g is None else g
    rerun = bool(g.get('IS_RERUN'))
    t0 = time.time()
    nb_t0 = g.get('NB_T0')
    el = (t0 - float(nb_t0)) / 3600 if isinstance(nb_t0, (int, float)) else 0.0
    if rerun and el > U3_START_MAX_H:
        print('[u3] session past %.2f h: submission.csv kept' % U3_START_MAX_H, flush=True)
        return None
    deadline = float(nb_t0) + U3_ABORT_H * 3600 if (rerun and isinstance(nb_t0, (int, float))) else float('inf')
    S = g.get('_C2_E160_STATE')
    if not (isinstance(S, dict) and (S.get('_audit') or {}).get('status') == 'applied'):
        if not rerun:
            raise RuntimeError('u3: the e160 state is missing or not applied in the commit run')
        print('[u3] e160 state missing or not applied: submission.csv kept', flush=True)
        return None
    fuse = sys.modules.get('gl_fuse')
    if fuse is None:
        import gl_fuse as fuse
    sub_path = os.path.join(work, 'submission.csv')
    sub = pd.read_csv(sub_path, dtype=str, keep_default_na=False)
    assert list(sub.columns) == ['molecule_id', 'smiles'], list(sub.columns)
    lm = {}                                   # = the e160 cell's _lm: evidence library_max per molecule, max with LIB_MAX
    ev = os.path.join(work, 'frozen_candidate_evidence.parquet')
    if os.path.isfile(ev):
        evdf = pd.read_parquet(ev, columns=['molecule_id', 'library_max'])
        lm = {str(k): float(v) for k, v in evdf.groupby('molecule_id')['library_max'].max().items()}
    lg = g.get('LIB_MAX')
    if isinstance(lg, dict):
        for k, v in lg.items():
            lm[str(k)] = max(lm.get(str(k), 0.0), float(v))
    if rerun:
        weak = set(str(m) for m in g['_weak_group'](work)) if U3_SKIP_WEAK else set()
        fires, st = _u3_decide(sub, S, lm, weak, U3_W, U3_LIB_GUARD, deadline, fuse)
    else:                                     # commit: guards off, so that the fusion is exercised on the visible lists
        fires, st = _u3_decide(sub, S, lm, set(), U3_W, None, deadline, fuse)
    res = _u3_apply(sub, fires)
    changed = int(sum(a != b for a, b in zip(sub.smiles, res.smiles)))
    assert changed == len(fires), (changed, len(fires))
    audit = dict(w=U3_W, lib_guard=U3_LIB_GUARD if rerun else None, skip_weak=bool(U3_SKIP_WEAK and rerun), rerun=rerun,
                 session_h=round(el, 3), lists=len(sub), stats=dict(st), changed=changed,
                 from_rank=dict(sorted(collections.Counter(r for _, _, r in fires.values()).items())), seconds=round(time.time() - t0, 1))
    with open(os.path.join(work, 'u3_audit.json'), 'w') as f:
        json.dump(dict(audit, fired=[dict(mid=m, lead=l, chal=c, rank=r) for m, (l, c, r) in fires.items()]), f, indent=1)
    if not rerun:
        res.to_csv(os.path.join(work, 'u3_commit_check.csv'), index=False)
        print('[u3] commit dry run, guards off (submission.csv unchanged):', json.dumps(audit), flush=True)
        return audit
    if changed:
        sub.to_csv(os.path.join(work, 'submission_pre_u3.csv'), index=False)
        res.to_csv(sub_path + '.u3_tmp', index=False)
        os.replace(sub_path + '.u3_tmp', sub_path)
    print('[u3] applied:', json.dumps(audit), flush=True)
    return audit


if U3_ON:
    try:
        _u3_run()
    except Exception:
        import traceback
        traceback.print_exc()
        if not globals().get('IS_RERUN'):
            raise
        print('[u3] failed in the scoring rerun: submission.csv kept', flush=True)
'''

CREDIT_U3 = (' The rule is khangtruong\'s (GitHub khangtruong-ui/enveda-casmi-2026, Phase 8 "submission_6", public 0.535 on the 0.531 '
             'notebook) and was reimplemented by cosmorin (Kaggle discussions 767847 / 767910, Dec 14, 0.535); the repository has no licence, '
             'so the cell is our own code written from its description.')
STEP = ('one new cell after the weak-group helper and before STRAT: the public "W3" rule. It runs the e160 cell\'s six-scorer '
        'same-formula fusion once more (GLACIER\'s `gl_fuse.rerank_multi`, the cached member scores and the e160 weights; nothing is '
        're-simulated) with the scorer weights × 3. If an isomer of the leader (same formula, another InChIKey-14) comes out first, it '
        'takes rank 1 and the old leader rank 2; nothing else moves. A flip needs more than two thirds of the weighted scorers. Lists with '
        'a library match ≥ 0.825 and the STRAT weak group are skipped; in the commit run the cell is a dry run with both guards off '
        '(submission.csv untouched); in the scoring rerun any error keeps the list of the cells above.' + CREDIT_U3)
LOG_U3 = ('**`[u3] commit dry run, guards off (submission.csv unchanged): {"w": 3.0, "lib_guard": null, … "stats": {…}, "changed": N, …}`** '
          'right after the e160 line (N is small or 0: in the commit run the e160 cell scores only 12 visible lists)')
WHY = ('On the public 0.531 notebook the rule reads 0.535 (khangtruong, Dec 10; cosmorin, Dec 14): about one molecule from rank 2 to '
       'rank 1. Our k1 step uses the same fusion but never moves rank 1, and neither does Iter17, so the three steps act on different '
       'places of the list. Hundreds of teams will submit the 0.535 notebook today; if the rule also wins on the private molecules, '
       'every one of them passes a final pair without it.')


def _insert_u3(nb):
    assert src(nb['cells'][M2.I_WEAK]).startswith('# ===== Ours: the weak group (helper)')
    assert src(nb['cells'][M2.I_STRAT]).startswith('# ===== Ours (STRAT): the late stages by molecule group')
    compile(U3_CELL, 'u3', 'exec')
    cell = dict(cell_type='code', execution_count=None, id='v174eu3w3cell1', metadata={'tags': []}, outputs=[], source=U3_CELL)
    nb['cells'].insert(M2.I_STRAT, cell)


def _lock_base():
    nb = M2._clean(M2.load_base())
    packed = M0.repack(src(nb['cells'][M2.I_LATE]), B, M7.edit_lock)
    assert packed.startswith(M0.NOTE)
    nb['cells'][M2.I_LATE]['source'] = M7.NOTE + packed[len(M0.NOTE):]
    return nb


def build_stack():
    nb = _lock_base()
    cell = dict(cell_type='code', execution_count=None, id='v167eit17b001', metadata={'tags': []}, outputs=[], source=M67.cell_source())
    assert src(nb['cells'][M2.I_PROOF]).startswith('import csv as _v66ag_csv') and len(nb['cells']) == 41
    nb['cells'].append(cell)
    kg = nb['metadata']['kaggle']
    assert len(kg['dataSources']) == 25
    kg['dataSources'] = list(kg['dataSources']) + [dict(M5.NEON_SOURCE)]
    _insert_u3(nb)
    assert len(nb['cells']) == 43
    name = 'v174e-nr1-k1lock-it17-u3'
    M2._header(nb, name, 'our 0.534 notebook (k1lock + "Iter17") + the public "W3" rule (rank-1 unlock of the six-scorer fusion at weight 3)',
               'v166e-nr1-k1lock-it17 (public 0.534; here with the Iter17 calling cell version 2, as v168e: the same scoring rerun, and the '
               'commit run passes) with ' + STEP,
               WHY,
               'Against v166e (0.534): 0.536–0.538 = the rule adds as on the public notebook → final-pick candidate; 0.535 = it adds in part; '
               '0.534 = it fires on no public list here or its flips cancel; 0.533 or lower = it clashes with k1lock or Iter17 → keep v166e.',
               'as v168e up to the e160 line `[e160_0524_strat_k1_6p_h1n1] {… "status": "applied", … "errors": 0 …}`, then ' + LOG_U3 +
               ', then `[strat] applied: …`, `[c2a] commit dry run ok …`, the proof line `{\'tag\': \'1202-casmi-exact-v66ag-376615142\', '
               '\'rows\': 400, …}`, and the Iter17 lines ending in `[it17] not applied (submission.csv unchanged): {… "commit_check": '
               '{"status": "ok", …}}`. If a cell stops with an error, do not submit: send me the last 40 lines of the log.')
    c0 = nb['cells'][0]
    assert c0['source'].count(M2.INPUTS) == 1
    c0['source'] = c0['source'].replace(M2.INPUTS, M5.INPUTS26)
    return M2._write(nb, name, dict(change='late cell: v157e (k1lock); new cell before STRAT: rank-1 unlock W 3 (public "W3" rule, our code); '
                                           'last cell: Iter17 (cosmorin), cell version 2',
                                    iter17_script_sha256=M5.SCRIPT_SHA, iter17_dataset_version=M5.NEON_SOURCE['sourceId'],
                                    u3=dict(w=3.0, lib_guard=0.825, skip_weak=True)))


def build_lock():
    nb = _lock_base()
    assert len(nb['cells']) == 41 and len(nb['metadata']['kaggle']['dataSources']) == 25
    _insert_u3(nb)
    name = 'v175e-nr1-k1lock-u3'
    M2._header(nb, name, 'our 0.532 notebook (k1lock) + the public "W3" rule (rank-1 unlock of the six-scorer fusion at weight 3)',
               'v157e-nr1-k1lock (public 0.532: the public 0.531 notebook with the six-scorer fusion run over the whole top 25 and rank 1 '
               'put back) with ' + STEP,
               WHY + ' This notebook has no Iter17 step, as v157e.',
               'Against v157e (0.532): 0.535–0.536 = the rule adds as on the public notebook; 0.533 = in part; 0.532 = no public effect here; '
               'lower = it clashes with k1lock.',
               'as v157e up to the e160 line `[e160_0524_strat_k1_6p_h1n1] {… "status": "applied", … "errors": 0 …}`, then ' + LOG_U3 +
               ', then `[strat] applied: …`, `[c2a] commit dry run ok …` and last the proof line `{\'tag\': \'1202-casmi-exact-v66ag-376615142\', '
               '\'rows\': 400, …}`. If a cell stops with an error, do not submit: send me the last 40 lines of the log.')
    return M2._write(nb, name, dict(change='late cell: v157e (k1lock); new cell before STRAT: rank-1 unlock W 3 (public "W3" rule, our code)',
                                    u3=dict(w=3.0, lib_guard=0.825, skip_weak=True)))


if __name__ == '__main__':
    print(build_stack())
    print(build_lock())
