"""v167e-nr1-it17b (and v168e-nr1-k1lock-it17b): the Iter17 calling cell, second version.

What the first runs showed (v165e / v166e commit runs, Dec 10): the function returned
'no active molecules (all shielded or <3 cands): submission unchanged'. Every molecule of the visible test file has a
library match >= 0.80 (the swap cell switches its library guard off in the commit run for the same reason), so Iter17
has nothing to do in a commit run. Our cell treated that as a failure and stopped the commit run. The scoring rerun
is not affected (there the cell never raises).

Second version of the cell:
  commit run  - the real call may return 'written' or 'no active molecules ...' (anything else raises);
              - then a CHECK: the same function on a COPY of submission.csv in a temporary folder with the library
                shield off (lib_shield_override={}), so that the eight scorers really run; it must write, with all
                eight scorers, the same candidates and the same rank 1. submission.csv itself is not touched by it.
  scoring rerun - unchanged from the first version (one real call; any problem keeps submission.csv).
"""
import os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import make_v150 as M0  # noqa: E402
import make_v152 as M2  # noqa: E402
import make_v157 as M7  # noqa: E402
import make_v165 as M5  # noqa: E402
from nbinfo import src  # noqa: E402

B = M0.BASES['h1n1']

OLD_HEAD = ("# This calling cell is ours (the author's own notebook is not public). It runs last.\n"
            "# Commit run: any problem raises, so a missing input is seen before a submission is spent.\n"
            "# Scoring rerun: any problem, or a late start, keeps submission.csv as the cells above wrote it.\n")
NEW_HEAD = ("# This calling cell is ours (the author's own notebook is not public). It runs last.\n"
            "# Commit run: every molecule of the visible test file has a library match >= 0.80, so the real call has nothing to\n"
            "# do there ('no active molecules'). The cell therefore also runs a CHECK: the same function on a copy of\n"
            "# submission.csv in a temporary folder with the library shield off, so that the eight scorers really run; any\n"
            "# problem in it raises. submission.csv itself is not touched by the check.\n"
            "# Scoring rerun: one real call; any problem, or a late start, keeps submission.csv as the cells above wrote it.\n")
OLD_CHECK = ("        if not rerun:\n"
             "            assert audit.get('status') == 'written', 'Iter17 did not write submission.csv: %s' % (audit.get('status'),)\n"
             "            assert audit.get('all_eight_self_ok') is True, 'not all eight scorers ran: %s' % (json.dumps(audit.get('models_used')),)\n"
             "            assert len(jn4) == 4 and changed > 0, (sorted(jn4), changed)\n")
NEW_CHECK = ("        if not rerun:\n"
             "            st = str(audit.get('status'))\n"
             "            assert st == 'written' or st.startswith('no active molecules'), 'Iter17 real call: %s' % (st,)\n"
             "            assert len(jn4) == 4, sorted(jn4)\n"
             "            info['commit_check'] = _it17_check(mod, sub_path, jn4, tp if (tp is not None and tp.is_file()) else None)\n")
OLD_DEF = "def _it17_run(work='/kaggle/working', g=None):\n"
NEW_DEF = ('''def _it17_check(mod, sub_path, jn4, tp):
    """Commit run only: the function on a copy of submission.csv, library shield off, in a temporary folder."""
    import json, shutil, tempfile, time
    from pathlib import Path
    t0 = time.time()
    tmp = Path(tempfile.mkdtemp(prefix='it17_check_'))
    try:
        cp = tmp / 'submission.csv'
        shutil.copyfile(sub_path, cp)
        ids0, L0 = _it17_lists(cp)
        audit = mod.run_neon17_e160_12arch_fdb_fusion(work_dir=tmp, sub_path=cp, jn4_cache=jn4, test_parquet=tp, lib_shield_override={})
        assert isinstance(audit, dict), type(audit)
        ids1, L1 = _it17_lists(cp)
        assert ids1 == ids0, 'check: molecule order changed'
        changed = 0
        for a, b in zip(L0, L1):
            assert len(b) == len(a) and all(b) and sorted(a) == sorted(b), 'check: candidate set changed'
            assert a[0] == b[0], 'check: rank 1 changed'
            changed += a != b
        out = dict(status=audit.get('status'), active=audit.get('n_active'), scorers=sorted((audit.get('models_used') or {}).keys()),
                   all_eight=bool(audit.get('all_eight_self_ok')), jn4_used=audit.get('n_jn4_used'), lists_changed=changed,
                   top5_changed=audit.get('top5_changed'), r1_moved=audit.get('r1_moved'), model_seconds=audit.get('model_seconds'),
                   seconds=round(time.time() - t0, 1))
        print('[it17] commit check on a copy (library shield off):', json.dumps(out), flush=True)
        assert audit.get('status') == 'written', 'check: Iter17 did not write: %s' % (audit.get('status'),)
        assert audit.get('all_eight_self_ok') is True, 'check: not all eight scorers ran: %s' % (json.dumps(audit.get('models_used')),)
        assert changed > 0 and audit.get('r1_moved') == 0, (changed, audit.get('r1_moved'))
        return dict(status='ok', lists_changed=changed, seconds=out['seconds'])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


''' + OLD_DEF)


def cell_source():
    s = M5.cell_source()
    s = M2._replace_once(s, '# ===== ours (v165e): the public "Iter17" step', '# ===== ours (v167e, second version of the v165e cell): the public "Iter17" step', 'title')
    s = M2._replace_once(s, OLD_HEAD, NEW_HEAD, 'head')
    s = M2._replace_once(s, OLD_CHECK, NEW_CHECK, 'check')
    s = M2._replace_once(s, OLD_DEF, NEW_DEF, 'def')
    compile(s, 'it17b', 'exec')
    return s


LOG = ('as the public 0.531 notebook up to the proof line `{\'tag\': \'1202-casmi-exact-v66ag-376615142\', \'rows\': 400, …}`; then, in the last '
       'cell: eight lines `[neon17_12arch] Scored … (w=…)`, `[neon17_12arch_fdb] COMPLETE: {"status": "written", …}`, '
       '**`[it17] commit check on a copy (library shield off): {"status": "written", … "all_eight": true, … "lists_changed": N, … "r1_moved": 0 …}`** '
       'and last `[it17] not applied (submission.csv unchanged): {… "status": "no active molecules (all shielded or <3 cands): submission '
       'unchanged", … "commit_check": {"status": "ok", …}}`. "Not applied" is correct in the commit run: every visible molecule has a library '
       'match, the step acts only in the scoring rerun. If the last cell stops with an error, send me the last 40 lines of the log.')
NOTE2 = (' **Second version of the cell (Dec 10):** in the first version (v165e / v166e) the commit run stopped in the last cell because the step '
         'has nothing to do on the visible test file; that was our check, not a fault of the step, and the scoring rerun is the same in both '
         'versions. This version lets that case pass and, in the commit run only, runs the eight scorers on a copy of the list as a real test.')


def _finish(nb, name, title, what, why, read, change):
    cell = dict(cell_type='code', execution_count=None, id='v167eit17b001', metadata={'tags': []}, outputs=[], source=cell_source())
    assert src(nb['cells'][M2.I_PROOF]).startswith('import csv as _v66ag_csv') and len(nb['cells']) == 41
    nb['cells'].append(cell)
    kg = nb['metadata']['kaggle']
    assert len(kg['dataSources']) == 25
    kg['dataSources'] = list(kg['dataSources']) + [dict(M5.NEON_SOURCE)]
    M2._header(nb, name, title, what, why, read, LOG)
    c0 = nb['cells'][0]
    assert c0['source'].count(M2.INPUTS) == 1
    c0['source'] = c0['source'].replace(M2.INPUTS, M5.INPUTS26)
    return M2._write(nb, name, dict(change=change, iter17_script_sha256=M5.SCRIPT_SHA, iter17_dataset_version=M5.NEON_SOURCE['sourceId']))


def build_plain():
    nb = M2._clean(M2.load_base())
    return _finish(nb, 'v167e-nr1-it17b', 'the public 0.531 notebook + the public "Iter17" step, cell version 2 — RUN ONLY, do not submit',
                   'The public notebook "CASMI26 LB 0.531 | Neural Rank-1 Swap" (Saner Turhaner, Apache 2.0), version 1, every cell byte for byte, with '
                   + M5.STEP + M5.RISK + NOTE2,
                   'To see in a commit log whether the eight scorers of the new dataset load and run on this notebook\'s inputs. In the scoring rerun '
                   'this notebook does exactly what v165e-nr1-it17 (already submitted) does, so it is NOT to be submitted: Save & Run All, then send '
                   'the finished notebook.',
                   'No score: a run-only check. Its commit log tells how to read the score of v165e-nr1-it17: check passed → the step ran in the '
                   'rerun; check failed → v165e is the plain 0.531 notebook and the cause is in the log.',
                   'new last cell: Iter17 (cosmorin), cell version 2 with a commit-run check')


def build_stack():
    nb = M2._clean(M2.load_base())
    packed = M0.repack(src(nb['cells'][M2.I_LATE]), B, M7.edit_lock)
    nb['cells'][M2.I_LATE]['source'] = M7.NOTE + packed[len(M0.NOTE):]
    return _finish(nb, 'v168e-nr1-k1lock-it17b', 'our 0.532 notebook (k1lock) + the public "Iter17" step, cell version 2',
                   'v157e-nr1-k1lock (public 0.532) with ' + M5.STEP + M5.RISK + NOTE2,
                   'The same as v166e-nr1-k1lock-it17 in the scoring rerun; kept ready in case a corrected stack is needed.',
                   'As v166e-nr1-k1lock-it17.',
                   'late cell: v157e (k1lock); new last cell: Iter17 (cosmorin), cell version 2')


if __name__ == '__main__':
    print(build_plain())
    print(build_stack())
