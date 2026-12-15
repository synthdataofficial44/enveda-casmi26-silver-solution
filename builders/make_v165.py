"""v165e-nr1-it17 and v166e-nr1-k1lock-it17: the public "Iter17" step (cosmorin, discussion 766558, Dec 10).

The step: one cell at the end that calls run_neon17_e160_12arch_fdb_fusion() from the public dataset
cosmorin/casmi26-neon-3neural-scorers (CC0; dataset version id 23626163, taken from the metadata of the author's
public notebook). Claimed: public 0.531 notebook 0.531 -> 0.532. The author's own notebook is not public (the public
"method note" holds one markdown cell), so the calling cell is OURS; the function runs with its own defaults, which
are the values the post gives (alpha_jn 0.45, w_log 0.31, rrf_alpha 0.25, lib_shield_tau 0.80).

v165e-nr1-it17         public 0.531 notebook + the Iter17 cell (the reproduction; a step independent of our k1 step)
v166e-nr1-k1lock-it17  v157e-nr1-k1lock (0.532) + the Iter17 cell (the stack)
"""
import copy, hashlib, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import make_v150 as M0  # noqa: E402
import make_v152 as M2  # noqa: E402
import make_v157 as M7  # noqa: E402
from nbinfo import src  # noqa: E402

B = M0.BASES['h1n1']
SCRIPT = os.path.join(ROOT, 'third_party', 'cosmorin', 'neon17_e160_12arch_fdb_fusion.py')
SCRIPT_SHA = hashlib.sha256(open(SCRIPT, 'rb').read()).hexdigest()
assert SCRIPT_SHA == '7053a276bd17d6d177e526fb43a08290a81bd228156fd2e4dc6ec55973701a7f' and os.path.getsize(SCRIPT) == 75964
NEON_SOURCE = {'sourceType': 'datasetVersion', 'sourceId': 23626163}      # from the metadata of the author's public notebook
CELL_ID = 'v165eit170001'

CELL = r'''# ===== ours (v165e): the public "Iter17" step (cosmorin, Kaggle discussion 766558, Dec 10) =====
# One call of run_neon17_e160_12arch_fdb_fusion() from the public dataset "CASMI26 Neon 3 Self-Trained Neural Scorers"
# (cosmorin/casmi26-neon-3neural-scorers, CC0). It re-orders ranks 2-25 of every list whose library match is below 0.80
# with eight scorers of that dataset and the four cached neural scores of the e160 cell (score = -log(1 + place) +
# 0.31 * fused z-score). Rank 1 never moves and no candidate is added or removed. The function runs with its own
# defaults (alpha_jn 0.45, w_log 0.31, rrf_alpha 0.25, lib_shield_tau 0.80), the values the author's post gives.
# This calling cell is ours (the author's own notebook is not public). It runs last.
# Commit run: any problem raises, so a missing input is seen before a submission is spent.
# Scoring rerun: any problem, or a late start, keeps submission.csv as the cells above wrote it.
IT17_ON = True
IT17_FILE = 'neon17_e160_12arch_fdb_fusion.py'
IT17_SHA256 = '__SHA__'     # the file as read on Dec 10 (75,964 bytes)
IT17_START_MAX_H = 8.60     # session hours (scoring rerun): later -> submission.csv kept
IT17_INPUT_ROOT = '/kaggle/input'


def _it17_load(path):
    import importlib.util, sys
    spec = importlib.util.spec_from_file_location('neon17_e160_12arch_fdb_fusion', str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _it17_lists(path):
    import pandas as pd
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    assert list(df.columns) == ['molecule_id', 'smiles'], list(df.columns)
    return [str(m) for m in df.molecule_id], [str(s).split(';') for s in df.smiles]


def _it17_run(work='/kaggle/working', g=None):
    import hashlib, json, time
    from pathlib import Path
    g = globals() if g is None else g
    rerun = bool(g.get('IS_RERUN'))
    t0 = time.time()
    el = (t0 - float(g['NB_T0'])) / 3600 if isinstance(g.get('NB_T0'), (int, float)) else 0.0
    work = Path(work)
    sub_path = work / 'submission.csv'
    info = dict(rerun=rerun, session_h=round(el, 3))
    if rerun and el > IT17_START_MAX_H:
        print('[it17] skipped (session %.2f h > %.2f h): submission.csv kept' % (el, IT17_START_MAX_H), flush=True)
        return None
    backup = sub_path.read_bytes()
    try:
        hits = sorted(Path(IT17_INPUT_ROOT).rglob(IT17_FILE), key=lambda p: (len(str(p)), str(p)))
        assert hits, 'input missing: the dataset cosmorin/casmi26-neon-3neural-scorers is not attached'
        sha = hashlib.sha256(hits[0].read_bytes()).hexdigest()
        assert sha == IT17_SHA256, 'the fusion script is not the one that was read: ' + sha
        ids0, L0 = _it17_lists(sub_path)
        S = g.get('_C2_E160_STATE')
        S = S if isinstance(S, dict) else {}
        jn4 = {k: S[n] for k, n in (('v10', '_v10_out'), ('v9', '_v9_out'), ('cp', '_cp_out'), ('v11', '_v11_out')) if isinstance(S.get(n), dict)}
        tp = Path(str(g['COMP'])) / 'test.parquet' if g.get('COMP') is not None else None
        mod = _it17_load(hits[0])
        audit = mod.run_neon17_e160_12arch_fdb_fusion(work_dir=work, sub_path=sub_path, jn4_cache=jn4,
                                                      test_parquet=tp if (tp is not None and tp.is_file()) else None)
        assert isinstance(audit, dict), type(audit)
        ids1, L1 = _it17_lists(sub_path)
        assert ids1 == ids0, 'molecule order changed'
        changed = 0
        for a, b in zip(L0, L1):
            assert len(b) == len(a) and all(b) and sorted(a) == sorted(b), 'candidate set changed'
            assert a[0] == b[0], 'rank 1 changed'
            changed += a != b
        info.update(status=audit.get('status'), active=audit.get('n_active'), lib_shielded=audit.get('n_lib_shielded'),
                    scorers=sorted((audit.get('models_used') or {}).keys()), all_eight=bool(audit.get('all_eight_self_ok')),
                    jn4_keys=sorted(jn4), jn4_used=audit.get('n_jn4_used'), lists_changed=changed, r1_moved=audit.get('r1_moved'),
                    seconds=round(time.time() - t0, 1))
        if not rerun:
            assert audit.get('status') == 'written', 'Iter17 did not write submission.csv: %s' % (audit.get('status'),)
            assert audit.get('all_eight_self_ok') is True, 'not all eight scorers ran: %s' % (json.dumps(audit.get('models_used')),)
            assert len(jn4) == 4 and changed > 0, (sorted(jn4), changed)
        print('[it17] applied:' if audit.get('status') == 'written' else '[it17] not applied (submission.csv unchanged):', json.dumps(info), flush=True)
        return info
    except Exception:
        sub_path.write_bytes(backup)        # whatever happened: the list of the cells above
        raise


if IT17_ON and __name__ != 'it17_test':
    try:
        _it17_run()
    except Exception:
        import traceback
        traceback.print_exc()
        if not globals().get('IS_RERUN'):
            raise
        print('[it17] failed in the scoring rerun: submission.csv kept as the cells above wrote it', flush=True)
'''

INPUTS26 = ('**Inputs (26, all attached in the file).** The 25 of the public 0.531 notebook (the competition; the 16 public datasets of the 0.521 '
            'notebook; the "CASMI26 scorer train v80" notebook output; `casmi26-iceberg` and `casmi26-glacier`; Mr.Liang\'s five scorer datasets) '
            '**plus one new public dataset: "CASMI26 Neon 3 Self-Trained Neural Scorers" (`cosmorin/casmi26-neon-3neural-scorers`, 1.22 GB).** '
            'If the right-hand panel shows only 25 inputs after the import, add that dataset by hand (Add Input → search the name). '
            'GPU T4 x2, internet off.')
LOG = ('as the public 0.531 notebook (`[e160_0524_strat_k1_6p_h1n1] {… "status": "applied", … "errors": 0 …}`, `[strat] applied: …`, '
       '`[c2a] commit dry run ok … would fire 0 | …`, the proof line `{\'tag\': \'1202-casmi-exact-v66ag-376615142\', \'rows\': 400, …}`), then eight '
       'lines `[neon17_12arch] Scored … (w=…)`, one line `[neon17_12arch_fdb] COMPLETE: {"status": "written", … "all_eight_self_ok": true, … '
       '"r1_moved": 0 …}` and last **`[it17] applied: {… "status": "written", … "all_eight": true, … "lists_changed": N, "r1_moved": 0 …}`**. '
       'If the commit run stops with an error in the last cell, do not submit: send me the last 30 lines of the log.')


def cell_source():
    s = CELL.replace('__SHA__', SCRIPT_SHA)
    assert '__SHA__' not in s
    compile(s, 'it17', 'exec')
    return s


def _finish(nb, name, title, what, why, read, change):
    cell = dict(cell_type='code', execution_count=None, id=CELL_ID, metadata={'tags': []}, outputs=[], source=cell_source())
    assert src(nb['cells'][M2.I_PROOF]).startswith('import csv as _v66ag_csv') and len(nb['cells']) == 41
    assert all(c.get('id') != CELL_ID for c in nb['cells'])
    nb['cells'].append(cell)                                           # last: after the public notebook's last cell
    kg = nb['metadata']['kaggle']
    assert NEON_SOURCE not in kg['dataSources'] and len(kg['dataSources']) == 25
    kg['dataSources'] = copy.deepcopy(kg['dataSources']) + [dict(NEON_SOURCE)]
    M2._header(nb, name, title, what, why, read, LOG)
    c0 = nb['cells'][0]
    assert c0['source'].count(M2.INPUTS) == 1
    c0['source'] = c0['source'].replace(M2.INPUTS, INPUTS26)
    return M2._write(nb, name, dict(change=change, iter17_script_sha256=SCRIPT_SHA, iter17_dataset_version=NEON_SOURCE['sourceId']))


STEP = ('one new last cell: the public "Iter17" step of cosmorin (Kaggle discussion 766558, Dec 10; dataset "CASMI26 Neon 3 Self-Trained '
        'Neural Scorers", CC0). The cell calls the dataset\'s own function `run_neon17_e160_12arch_fdb_fusion` with its defaults: ranks 2–25 of '
        'every list whose library match is below 0.80 are re-ordered by eight scorers of that dataset and the four cached neural scores of the '
        'e160 cell; rank 1 never moves; no candidate is added or removed. The calling cell is ours (the author\'s own notebook is not public): '
        'it checks the script\'s checksum, runs the function, and verifies that every list kept its rank 1 and its candidates; in the scoring '
        'rerun any problem keeps the list of the cells above.')
RISK = (' Note: the eight scorers were trained by another participant and published on Dec 10; like the other public scorer datasets of this '
        'notebook they are used as published.')


def build_plain():
    nb = M2._clean(M2.load_base())
    return _finish(nb, 'v165e-nr1-it17', 'the public 0.531 notebook + the public "Iter17" step',
                   'The public notebook "CASMI26 LB 0.531 | Neural Rank-1 Swap" (Saner Turhaner, Apache 2.0), version 1, every cell byte for byte, with '
                   + STEP + RISK,
                   'The author reports 0.531 → 0.532 for exactly this combination. It is a step independent of our own 0.532 step (the whole-list '
                   'fusion), so it is both an early copy of a recipe that others will copy and a candidate for the second final pick.',
                   'Against the public notebook (0.531): 0.532 = the published result reproduced; 0.531 = our calling cell differs from the '
                   'author\'s or the gain is not there; lower = closed.',
                   'new last cell: Iter17 (cosmorin) on the public 0.531 notebook')


def build_stack():
    nb = M2._clean(M2.load_base())
    packed = M0.repack(src(nb['cells'][M2.I_LATE]), B, M7.edit_lock)
    assert packed.startswith(M0.NOTE)
    nb['cells'][M2.I_LATE]['source'] = M7.NOTE + packed[len(M0.NOTE):]
    return _finish(nb, 'v166e-nr1-k1lock-it17', 'our 0.532 notebook (k1lock) + the public "Iter17" step',
                   'v157e-nr1-k1lock (the public 0.531 notebook with the six-scorer fusion run over the whole top 25 and rank 1 put back; public '
                   '0.532) with ' + STEP + RISK,
                   'Two steps that each read +0.001 on the public 0.531 notebook and work differently: ours re-orders same-formula candidates '
                   'inside the six-scorer fusion, Iter17 re-orders ranks 2–25 of the final list with other scorers. Neither moves rank 1.',
                   'Against 0.532 (each step alone): 0.533 or more = the steps add up (new best, pick A); 0.532 = they act on the same molecule or '
                   'one undoes the other; lower = they interfere.',
                   'late cell: v157e (k1lock); new last cell: Iter17 (cosmorin)')


if __name__ == '__main__':
    print(build_plain())
    print(build_stack())
