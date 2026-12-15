"""Tests for v167e-nr1-it17b / v168e-nr1-k1lock-it17b (second version of the Iter17 calling cell).

A. Structure: as v165e / v166e with the new last cell; 26 inputs.
B. Commit run with a stand-in function: the real call may return 'no active molecules ...' (the visible test file) or
   'written'; then the check runs the function on a COPY with lib_shield_override={} in a temporary folder that is
   removed afterwards; any problem in the real call or in the check raises; submission.csv is never touched by the check.
C. Scoring rerun: one call only, and the same results as the first version of the cell for every stand-in behaviour.
"""
import ast, contextlib, io, json, os, shutil, sys, tempfile, time
from pathlib import Path

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'builders')); sys.path.insert(0, os.path.join(ROOT, 'tests'))
from nbinfo import load, src  # noqa: E402
import make_v152 as M2  # noqa: E402
import make_v165 as M5  # noqa: E402
import make_v167 as M67  # noqa: E402
import test_v165 as T5  # noqa: E402

PUB = load(M2.BASE_PATH); P = [src(c) for c in PUB['cells']]
LOCK = [src(c) for c in load(os.path.join(ROOT, 'build', 'casmi26-v157e-nr1-k1lock.ipynb'))['cells']]
CELL1, CELL2 = M5.cell_source(), M67.cell_source()
NOACT = 'no active molecules (all shielded or <3 cands): submission unchanged'
ok = []


def test_structure():
    for name, ref in (('v167e-nr1-it17b', P), ('v168e-nr1-k1lock-it17b', LOCK)):
        path = os.path.join(ROOT, 'build', 'casmi26-%s.ipynb' % name)
        nb = load(path); S = [src(c) for c in nb['cells']]
        assert len(S) == 42 and S[0].startswith('## ' + name + ' ·') and S[0].endswith(P[0]) and 'Inputs (26' in S[0]
        assert S[1:41] == ref[1:41] and S[41] == CELL2
        kg, pk = nb['metadata']['kaggle'], PUB['metadata']['kaggle']
        assert kg['dataSources'] == pk['dataSources'] + [M5.NEON_SOURCE] and {k: v for k, v in kg.items() if k != 'dataSources'} == {k: v for k, v in pk.items() if k != 'dataSources'}
        for c in nb['cells']:
            if c['cell_type'] == 'code':
                assert c['outputs'] == [] and c['execution_count'] is None
        raw = open(path, 'rb').read()
        assert len(raw) < 1_000_000 and sum(len(s.encode()) for s in S) < 970_000 and json.loads(raw.decode('utf-8')) == nb
    # the keywords of both calls exist in the real script
    tree = ast.parse(open(M5.SCRIPT, encoding='utf-8').read())
    fn = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'run_neon17_e160_12arch_fdb_fusion'][0]
    names = {x.arg for x in fn.args.args}
    calls = [n for n in ast.walk(ast.parse(CELL2)) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == 'run_neon17_e160_12arch_fdb_fusion']
    assert len(calls) == 2 and all({k.arg for k in c.keywords} <= names for c in calls)
    assert sorted(len(c.keywords) for c in calls) == [4, 5]
    text = open(M5.SCRIPT, encoding='utf-8').read()
    assert 'lib_max_map = dict(lib_shield_override) if lib_shield_override is not None else n5._load_lib_shield(work_dir)' in text
    assert 'audit["status"] = "no active molecules (all shielded or <3 cands): submission unchanged"' in text
    ok.append('structure; both calls use keywords of the real script; the shield override and the no-active status are the script\'s')


class Stub:
    def __init__(self, mode, check='good'):
        self.mode, self.check, self.calls = mode, check, []

    def run_neon17_e160_12arch_fdb_fusion(self, **kw):
        import pandas as pd
        self.calls.append(dict(kw))
        is_check = 'lib_shield_override' in kw
        mode = self.check if is_check else self.mode
        sub = Path(kw['sub_path'])
        assert sub.is_file() and Path(kw['work_dir']).is_dir()
        if mode == 'noactive':
            return dict(status=NOACT, n_active=0, n_lib_shielded=6)
        if mode == 'early':
            return dict(status='missing models')
        df = pd.read_csv(sub, dtype=str, keep_default_na=False)
        new = []
        for k, s in enumerate(df.smiles):
            L = s.split(';')
            if len(L) >= 3:
                L = [L[0]] + L[1:][::-1]
                if mode == 'bad_r1' and k == 0:
                    L[0], L[1] = L[1], L[0]
                if mode == 'drop' and k == 0:
                    L = L[:-1]
            new.append(';'.join(L))
        df.assign(smiles=new).to_csv(sub, index=False)
        if mode == 'raise':
            raise RuntimeError('boom after writing')
        n = 7 if mode == 'seven' else 8
        return dict(status='written', n_active=4, n_lib_shielded=0, models_used={'m%d' % i: 0.1 for i in range(n)}, all_eight_self_ok=(n == 8),
                    n_jn4_used=2, r1_moved=0, top5_changed=4, model_seconds={'m0': 1.0})


def run(cell, mode, rerun, check='good', **kw):
    with tempfile.TemporaryDirectory() as tmp:
        work, inp, comp, g, S = T5.world(tmp, rerun, **kw)
        ns = {'__name__': 'it17_test'}
        exec(compile(cell, 'it17', 'exec'), ns)
        stub = Stub(mode, check)
        ns['IT17_INPUT_ROOT'] = str(inp); ns['_it17_load'] = lambda p: stub
        before = (work / 'submission.csv').read_bytes()
        out, err, buf = None, None, io.StringIO()
        with contextlib.redirect_stdout(buf):
            try:
                out = ns['_it17_run'](str(work), g)
            except Exception as e:                                                # noqa: BLE001
                err = e
        after = (work / 'submission.csv').read_bytes()
        left = [str(c['work_dir']) for c in stub.calls if 'lib_shield_override' in c and Path(str(c['work_dir'])).exists()]
        return dict(out=out, err=err, same=before == after, calls=stub.calls, log=buf.getvalue(), work=work, comp=comp, after=after, left=left)


def test_commit():
    # the visible test file: nothing active in the real call, the check on a copy passes
    r = run(CELL2, 'noactive', False)
    assert r['err'] is None and r['same'] and len(r['calls']) == 2 and not r['left'], (r['err'], r['left'])
    real, chk = r['calls']
    assert 'lib_shield_override' not in real and Path(real['work_dir']) == r['work'] and Path(real['sub_path']) == r['work'] / 'submission.csv'
    assert chk['lib_shield_override'] == {} and Path(chk['sub_path']) != r['work'] / 'submission.csv' and Path(chk['work_dir']) != r['work']
    assert Path(chk['sub_path']).parent == Path(chk['work_dir']) and set(chk['jn4_cache']) == {'v10', 'v9', 'cp', 'v11'} and Path(chk['test_parquet']) == r['comp'] / 'test.parquet'
    assert r['out']['status'] == NOACT and r['out']['commit_check'] == dict(status='ok', lists_changed=4, seconds=r['out']['commit_check']['seconds'])
    assert '[it17] commit check on a copy (library shield off):' in r['log'] and '[it17] not applied (submission.csv unchanged):' in r['log']
    # a real call that writes (not the case on the visible file, but allowed) + the check
    r = run(CELL2, 'good', False)
    assert r['err'] is None and not r['same'] and len(r['calls']) == 2 and '[it17] applied:' in r['log'] and not r['left']
    # the real call with another status: error, no check
    r = run(CELL2, 'early', False); assert r['err'] is not None and r['same'] and len(r['calls']) == 1
    # every problem inside the check: error, submission.csv untouched, temporary folder removed
    for chk in ('early', 'noactive', 'seven', 'bad_r1', 'drop', 'raise'):
        r = run(CELL2, 'noactive', False, check=chk)
        assert r['err'] is not None and r['same'] and len(r['calls']) == 2 and not r['left'], (chk, r['err'])
    r = run(CELL2, 'noactive', False, state=False); assert r['err'] is not None and r['same']
    r = run(CELL2, 'noactive', False, script='none'); assert r['err'] is not None and r['same'] and not r['calls']
    ok.append('commit run: no-active accepted, check on a copy with the shield off (6 kinds of failure raise), submission.csv untouched by the check')


def test_rerun_equals_v1():
    for mode, kw in (('good', {}), ('noactive', {}), ('early', {}), ('seven', {}), ('bad_r1', {}), ('drop', {}), ('raise', {}),
                     ('good', dict(script='none')), ('good', dict(script='changed')), ('good', dict(state=False)), ('good', dict(hours=8.7))):
        a, b = run(CELL1, mode, True, **kw), run(CELL2, mode, True, **kw)
        assert (a['err'] is None) == (b['err'] is None) and type(a['err']) is type(b['err']), (mode, kw, a['err'], b['err'])
        assert a['after'] == b['after'] and a['same'] == b['same'] and len(a['calls']) == len(b['calls']) <= 1
        assert all('lib_shield_override' not in c for c in b['calls'])                       # no check in the rerun
        strip = lambda o: None if o is None else {k: v for k, v in o.items() if k not in ('seconds', 'session_h')}
        assert strip(a['out']) == strip(b['out']), (mode, kw)
    ok.append('scoring rerun: one call, identical to the first version of the cell in 11 cases')


if __name__ == '__main__':
    test_structure()
    test_commit()
    test_rerun_equals_v1()
    print('PASSED:', '; '.join(ok))
