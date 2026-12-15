"""Tests for v165e-nr1-it17 and v166e-nr1-k1lock-it17 (the public "Iter17" step as a new last cell).

A. Structure: 42 cells; cells 1-40 are the public 0.531 notebook's (v165e) / v157e-nr1-k1lock's (v166e) byte for byte;
   the last cell is our calling cell; the Kaggle metadata is the public notebook's + one data source (26).
B. The calling cell against the REAL script text (static): the function exists, takes the keywords we pass, and its
   defaults are the values of the author's post.
C. The calling cell's behaviour with a stand-in for the function (the real one needs torch, the checkpoints and the
   pipeline's files): arguments passed; commit run raises on every problem; scoring rerun never changes
   submission.csv on a problem; rank 1 and the candidate sets are verified; late start is skipped in the rerun.
"""
import ast, contextlib, io, json, os, shutil, sys, tempfile, time
from pathlib import Path

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'builders'))
from nbinfo import load, src  # noqa: E402
import make_v152 as M2  # noqa: E402
import make_v165 as M5  # noqa: E402

PUB = load(M2.BASE_PATH); P = [src(c) for c in PUB['cells']]
LOCK = [src(c) for c in load(os.path.join(ROOT, 'build', 'casmi26-v157e-nr1-k1lock.ipynb'))['cells']]
CELL = M5.cell_source()
ok = []


def test_structure():
    for name, ref in (('v165e-nr1-it17', P), ('v166e-nr1-k1lock-it17', LOCK)):
        path = os.path.join(ROOT, 'build', 'casmi26-%s.ipynb' % name)
        nb = load(path); S = [src(c) for c in nb['cells']]
        assert len(S) == 42 and S[0].startswith('## ' + name + ' ·') and S[0].endswith(P[0]) and 'Inputs (26' in S[0] and 'Inputs (25' not in S[0]
        assert S[1:41] == ref[1:41], [i for i in range(1, 41) if S[i] != ref[i]]
        assert S[41] == CELL and nb['cells'][41]['cell_type'] == 'code'
        if name.startswith('v165e'):
            assert S[1:41] == P[1:41]                                             # every public cell byte for byte
        else:
            assert [i for i in range(1, 41) if S[i] != P[i]] == [M2.I_LATE]
        kg, pk = nb['metadata']['kaggle'], PUB['metadata']['kaggle']
        assert kg['dataSources'] == pk['dataSources'] + [M5.NEON_SOURCE] and len(kg['dataSources']) == 26
        assert {k: v for k, v in kg.items() if k != 'dataSources'} == {k: v for k, v in pk.items() if k != 'dataSources'}
        assert len({json.dumps(d, sort_keys=True) for d in kg['dataSources']}) == 26
        for c in nb['cells']:
            if c['cell_type'] == 'code':
                assert c['outputs'] == [] and c['execution_count'] is None
        raw = open(path, 'rb').read()
        assert len(raw) < 1_000_000 and sum(len(s.encode()) for s in S) < 970_000 and json.loads(raw.decode('utf-8')) == nb
        compile(S[41], 'it17', 'exec')
    ok.append('structure (42 cells, public cells untouched, 26 inputs)')


def test_static_against_script():
    tree = ast.parse(open(M5.SCRIPT, encoding='utf-8').read())
    fn = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'run_neon17_e160_12arch_fdb_fusion']
    assert len(fn) == 1
    a = fn[0].args; names = [x.arg for x in a.args]; d = dict(zip(names[len(names) - len(a.defaults):], [ast.literal_eval(x) if not isinstance(x, ast.Call) else ast.unparse(x) for x in a.defaults]))
    assert names[:2] == ['work_dir', 'sub_path'] and {'jn4_cache', 'test_parquet'} <= set(names)
    assert (d['alpha_jn'], d['w_log'], d['rrf_alpha'], d['lib_shield_tau']) == (0.45, 0.31, 0.25, 0.8) and d['assets_root'] == "Path('/kaggle/input')"
    call = [n for n in ast.walk(ast.parse(CELL)) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == 'run_neon17_e160_12arch_fdb_fusion']
    assert len(call) == 1 and not call[0].args and {k.arg for k in call[0].keywords} == {'work_dir', 'sub_path', 'jn4_cache', 'test_parquet'}
    text = open(M5.SCRIPT, encoding='utf-8').read()
    for needle in ('jn4_weights = [("v10", 0.48), ("v9", 0.22), ("cp", 0.16), ("v11", 0.14)]', 'order = np.concatenate([[0], 1 + np.argsort(-sc[1:], kind="stable")])',
                   'assert a.split(";")[0] == b.split(";")[0], "Rank-1 changed under KEEP1!"', 'os.replace(tmp_path, sub_path)', 'audit["all_eight_self_ok"] = (len(used_weights) == 8)'):
        assert needle in text, needle
    assert ("IT17_SHA256 = '%s'" % M5.SCRIPT_SHA) in CELL
    ok.append('static: entry point, keywords, defaults and the rank-1 guard of the real script')


class Stub:
    def __init__(self, mode):
        self.mode, self.calls = mode, []

    def run_neon17_e160_12arch_fdb_fusion(self, **kw):
        import pandas as pd
        self.calls.append(kw)
        sub = Path(kw['sub_path'])
        df = pd.read_csv(sub, dtype=str, keep_default_na=False)
        if self.mode == 'early':
            return dict(status='missing models')
        new = []
        for k, s in enumerate(df.smiles):
            L = s.split(';')
            if len(L) >= 3:
                L = [L[0]] + L[1:][::-1]
                if self.mode == 'bad_r1' and k == 0:
                    L[0], L[1] = L[1], L[0]
                if self.mode == 'drop' and k == 0:
                    L = L[:-1]
            new.append(';'.join(L))
        df.assign(smiles=new).to_csv(sub, index=False)
        if self.mode == 'raise':
            raise RuntimeError('boom after writing')
        n = 7 if self.mode == 'seven' else 8
        return dict(status='written', n_active=3, n_lib_shielded=1, models_used={'m%d' % i: 0.1 for i in range(n)}, all_eight_self_ok=(n == 8),
                    n_jn4_used=2, r1_moved=0)


def world(tmp, rerun, hours=0.5, script='real', state=True):
    import pandas as pd
    work = Path(tmp) / 'work'; inp = Path(tmp) / 'input'; comp = Path(tmp) / 'comp'
    for d in (work, inp / 'neon' / 'sub', comp):
        d.mkdir(parents=True, exist_ok=True)
    (comp / 'test.parquet').write_bytes(b'x')
    pool = ['S%02d' % i for i in range(30)]
    lists = [pool[:25], pool[3:28], pool[:3], pool[:2], pool[:1], pool[5:15]]
    pd.DataFrame(dict(molecule_id=['m%d' % i for i in range(6)], smiles=[';'.join(x) for x in lists])).to_csv(work / 'submission.csv', index=False)
    if script == 'real':
        shutil.copyfile(M5.SCRIPT, inp / 'neon' / 'sub' / 'neon17_e160_12arch_fdb_fusion.py')
    elif script == 'changed':
        (inp / 'neon' / 'sub' / 'neon17_e160_12arch_fdb_fusion.py').write_bytes(open(M5.SCRIPT, 'rb').read() + b'\n# x\n')
    S = dict(_v10_out={'m0': {}}, _v9_out={}, _cp_out={}, _v11_out={}, _ice_out={}, _audit={})
    g = dict(IS_RERUN=rerun, NB_T0=time.time() - hours * 3600, COMP=comp)
    if state:
        g['_C2_E160_STATE'] = S
    return work, inp, comp, g, S


def run(mode, rerun, **kw):
    with tempfile.TemporaryDirectory() as tmp:
        work, inp, comp, g, S = world(tmp, rerun, **kw)
        ns = {'__name__': 'it17_test'}
        exec(compile(CELL, 'it17', 'exec'), ns)
        stub = Stub(mode)
        ns['IT17_INPUT_ROOT'] = str(inp); ns['_it17_load'] = lambda p: stub
        before = (work / 'submission.csv').read_bytes()
        out, err = None, None
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            try:
                out = ns['_it17_run'](str(work), g)
            except Exception as e:                                                # noqa: BLE001
                err = e
        after = (work / 'submission.csv').read_bytes()
        return dict(out=out, err=err, same=before == after, calls=stub.calls, log=buf.getvalue(), work=work, comp=comp, S=S, before=before, after=after)


def test_behaviour():
    # the good case, commit and rerun: applied; arguments as intended
    for rerun in (False, True):
        r = run('good', rerun)
        assert r['err'] is None and r['out']['status'] == 'written' and r['out']['all_eight'] and r['out']['lists_changed'] == 4 and not r['same'], (r['err'], r['out'])      # the lists with 25, 25, 3 and 10 candidates
        assert '[it17] applied:' in r['log'] and len(r['calls']) == 1
        kw = r['calls'][0]
        assert set(kw) == {'work_dir', 'sub_path', 'jn4_cache', 'test_parquet'} and Path(kw['work_dir']) == r['work'] and Path(kw['sub_path']) == r['work'] / 'submission.csv'
        assert set(kw['jn4_cache']) == {'v10', 'v9', 'cp', 'v11'} and kw['jn4_cache']['v10'] is r['S']['_v10_out'] and kw['jn4_cache']['v11'] is r['S']['_v11_out']
        assert Path(kw['test_parquet']) == r['comp'] / 'test.parquet'
        rows = r['after'].decode().strip().split('\n')[1:]; old = r['before'].decode().strip().split('\n')[1:]
        for a, b in zip(old, rows):
            la, lb = a.split(',')[1].split(';'), b.split(',')[1].split(';')
            assert la[0] == lb[0] and sorted(la) == sorted(lb)
    # problems in the commit run: always an error, submission.csv restored
    for mode, kw in (('early', {}), ('seven', {}), ('bad_r1', {}), ('drop', {}), ('raise', {}), ('good', dict(script='none')), ('good', dict(script='changed')),
                     ('good', dict(state=False))):
        r = run(mode, False, **kw)
        assert r['err'] is not None and r['same'], (mode, kw, r['err'])
    # the same problems in the scoring rerun: submission.csv is never left changed by a faulty run
    for mode, kw, raises, same in (('early', {}, False, True), ('bad_r1', {}, True, True), ('drop', {}, True, True), ('raise', {}, True, True),
                                   ('good', dict(script='none'), True, True), ('good', dict(script='changed'), True, True),
                                   ('seven', {}, False, False), ('good', dict(state=False), False, False)):
        r = run(mode, True, **kw)
        assert (r['err'] is not None) == raises and r['same'] == same, (mode, kw, r['err'], r['same'])
    r = run('early', True); assert '[it17] not applied' in r['log']
    # a late start in the rerun is skipped; in the commit run the clock is not consulted
    r = run('good', True, hours=8.7); assert r['out'] is None and r['err'] is None and r['same'] and not r['calls'] and '[it17] skipped' in r['log']
    r = run('good', True, hours=8.5); assert r['out'] is not None and not r['same']
    r = run('good', False, hours=8.7); assert r['out'] is not None and not r['same']
    # the cell's own last block: a failure stops the commit run and is swallowed in the rerun
    for rerun in (False, True):
        ns = {'__name__': 'cell', 'IS_RERUN': rerun, 'NB_T0': time.time()}
        buf = io.StringIO(); err = None
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(io.StringIO()):
            try:
                exec(compile(CELL, 'it17', 'exec'), ns)                              # /kaggle/working does not exist here -> the run fails
            except Exception as e:                                                # noqa: BLE001
                err = e
        assert (err is None) == rerun and (('[it17] failed in the scoring rerun' in buf.getvalue()) == rerun)
    ok.append('calling cell: arguments; commit raises on 8 kinds of problem and restores; rerun never keeps a faulty result; late start skipped; last block')


if __name__ == '__main__':
    test_structure()
    test_static_against_script()
    test_behaviour()
    print('PASSED:', '; '.join(ok))
