"""v152e: the public 0.531 notebook ("CASMI26 LB 0.531 | Neural Rank-1 Swap", Saner Turhaner, Apache 2.0) + variants.

Base file: third_party/sanpier/casmi26-lb-0-531-neural-rank-1-swap_v1.ipynb = version 1 (the scored one; run
2026-12-07 00:12 UTC), downloaded from Kaggle, outputs stripped.
Read as data only; never executed here.

It is Mr.Liang's 0.526 notebook (six-scorer fusion, rank 1 fixed, weak-group restore) with:
  - the analog channel's neighbour count 8 -> 12 (as in Kydyrbek Kozykorpesh's 0.527 notebook),
  - one line in the late cell that keeps the scorers' outputs for a later cell,
  - a new last cell: on lists that ICEBERG and GLACIER could not score, where all four neural scorers put a same-formula
    candidate above the leader, that candidate takes rank 1 and the leader rank 2 - for the 15 lists with the largest
    agreed margin (library-matched lists excluded). Arm 'b' (the same rule on lists ICE/GL did score) is computed for the
    log only.

Variants
  base : every code cell byte for byte (our header is prepended to the first markdown cell)
  a30  : the cap of arm a 15 -> 30 (one constant)
  ab   : arm b is live as well, own cap of 15 (one line)
"""
import copy, hashlib, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from nbinfo import load, src, digest  # noqa: E402

BASE_PATH = os.path.join(ROOT, 'third_party', 'sanpier', 'casmi26-lb-0-531-neural-rank-1-swap_v1.ipynb')
BASE_SHA = 'edd63a13c56370d8'
OUT = os.path.join(ROOT, 'build')
KAGGLE_SOURCE_LIMIT = 1_000_000
I_FILES, I_SNAP, I_LATE, I_WEAK, I_STRAT, I_C2, I_PROOF = 31, 35, 36, 37, 38, 39, 40

CAP_OLD = "C2_CAP = {'a': 15, 'b': 15, 'c': 25}.get(C2_ARM, 25)   #"
CAP_NEW = "C2_CAP = {'a': 30, 'b': 15, 'c': 25}.get(C2_ARM, 25)   # ours (v152e-a30): arm a's cap 15 -> 30 #"
AB_OLD = "        sel = fires[C2_ARM]\n"
AB_NEW = "        sel = fires[C2_ARM] + [e for e in fires['b'] if e['mid'] not in sets[C2_ARM]]      # ours (v152e-ab): arm b (lists ICE/GL did score) is live too, with its own cap\n"

CREDIT = ('Credits for the notebook below: Saner Turhaner (this notebook: the neural rank-1 swap), Mr.Liang (the six-scorer fusion '
          'and its five scorer datasets), Kydyrbek Kozykorpesh (analog neighbours 12; overlay + ICE+GL combination), Omer Faruk Merey '
          '(the late stages by molecule group), koushikrudra (the analog rank-2 insert), José Pedro Solano (V66AG), dennis6886 (the '
          'reproduction), adityaraj0612 and ahmedberatozer (ICE + GL), Ishan Karnick (virtual tier, the weak group), the "From Peaks '
          'to Structures" base.')

INPUTS = ('**Inputs (25, all attached in the file — the public 0.531 notebook\'s own).** The same 25 as our v150 and v151 notebooks: the '
          'competition; the 16 public datasets of the 0.521 notebook; the "CASMI26 scorer train v80" notebook output; `casmi26-iceberg` '
          'and `casmi26-glacier`; and Mr.Liang\'s five scorer datasets ("CASMI26 Scorer V10 FwdFrag GPS Rearrange", "CASMI26 Scorer V11 '
          'MultiSpec IsomerCrossPhys GPS", "CASMI26 Scorer V7 CrossPhys", "CASMI26 Scorer V7-XInst (Cross-Inst + 2D GNN)", '
          '"casmi26-scorer-v9-fwdfrag"). GPU T4 x2, internet off.')


def _replace_once(s, old, new, what):
    assert s.count(old) == 1, (what, s.count(old))
    return s.replace(old, new)


def load_base():
    nb = load(BASE_PATH)
    assert digest(nb).startswith(BASE_SHA), digest(nb)
    assert len(nb['cells']) == 41
    heads = {I_SNAP: '# ours: snapshot of the answer lists', I_LATE: '# Cell 36: e160_0524_strat_k1_6p_h1n1', I_WEAK: '# ===== Ours: the weak group (helper)',
             I_STRAT: '# ===== Ours (STRAT): the late stages by molecule group', I_C2: '# ===== ours (7 Dec, real attempt from council branch C2, arm a): NEURAL RANK-1 SWAP',
             I_PROOF: 'import csv as _v66ag_csv'}
    for i, h in heads.items():
        assert src(nb['cells'][i]).startswith(h), (i, src(nb['cells'][i])[:60])
    c2 = src(nb['cells'][I_C2])
    assert "C2_ARM = 'a'\n" in c2 and 'C2_LIB_GUARD = 0.825' in c2
    return nb


def _clean(nb):
    out = copy.deepcopy(nb)
    for c in out['cells']:
        c['source'] = src(c)
        c['metadata'] = {'tags': []}
        if c['cell_type'] == 'code':
            c['execution_count'] = None
            c['outputs'] = []
        else:
            c.pop('outputs', None); c.pop('execution_count', None)
    md = out['metadata']
    md.pop('papermill', None)
    kg = md['kaggle']
    assert len(kg['dataSources']) == 25 and kg['isInternetEnabled'] is False and kg.get('dockerImageVersionId') == 31523
    return out


def _header(nb, name, title, what, why, read, log):
    c0 = nb['cells'][0]
    assert c0['cell_type'] == 'markdown'
    c0['source'] = ('## %s · %s\n\n**What it is.** %s %s\n\n**Why.** %s\n\n**Reading the score.** %s\n\n'
                    '**Log (commit run).** %s\n\n%s\n\n---\n\n' % (name, title, what, CREDIT, why, read, log, INPUTS)) + c0['source']


def _write(nb, name, meta):
    nb['metadata']['casmi'] = dict(build=name, base='public "CASMI26 LB 0.531 | Neural Rank-1 Swap" (Saner Turhaner), version 1 (the scored run of '
                                   'Dec 7 00:12 UTC), the user\'s download of Dec 7', base_cells_sha256=digest(load(BASE_PATH)), **meta)
    path = os.path.join(OUT, 'casmi26-%s.ipynb' % name)
    raw = json.dumps(nb, indent=1, ensure_ascii=False)
    n = sum(len(src(c).encode('utf-8')) for c in nb['cells'])
    assert n < 0.97 * KAGGLE_SOURCE_LIMIT, n
    assert len(raw.encode('utf-8')) < KAGGLE_SOURCE_LIMIT, len(raw.encode('utf-8'))
    with open(path, 'w', encoding='utf-8') as f:
        f.write(raw)
    print('%-28s cells %d  source %d B  file %d B  sha %s' % (name, len(nb['cells']), n, len(raw.encode('utf-8')),
                                                             hashlib.sha256(raw.encode('utf-8')).hexdigest()[:16]))
    return path


LOG_BASE = ('`[e160_0524_strat_k1_6p_h1n1] {… "status": "applied", … "errors": 0 …}`, `[strat] applied: {"group": "weak", …}`, then '
            '`[c2a] commit dry run ok (submission.csv unchanged): would fire %s | …` and the last line '
            '`{\'tag\': \'1202-casmi-exact-v66ag-376615142\', \'rows\': 400, …}`.')


def build_base():
    nb = _clean(load_base())
    name = 'v152e-nr1-base'
    _header(nb, name, 'the public 0.531 notebook, code unchanged — the floor',
            'The public notebook "CASMI26 LB 0.531 | Neural Rank-1 Swap" (Saner Turhaner, Apache 2.0), version 1 (the one that scored 0.531), every code cell byte for byte.',
            'A plain copy puts us in the block of its forks (the board lists equal scores in the order they were reached) and is the reference for the variants.',
            'Should read 0.531.', LOG_BASE % '0')
    return _write(nb, name, dict(change='none (header only)'))


def build_a30():
    nb = _clean(load_base())
    c = src(nb['cells'][I_C2])
    nb['cells'][I_C2]['source'] = _replace_once(c, CAP_OLD, CAP_NEW, 'cap')
    compile(nb['cells'][I_C2]['source'], 'c2', 'exec')
    name = 'v152e-nr1-a30'
    _header(nb, name, 'the public 0.531 notebook with the swap on 30 lists instead of 15 — a probe',
            'The public notebook "CASMI26 LB 0.531 | Neural Rank-1 Swap" (Saner Turhaner, Apache 2.0), version 1, with one constant changed: its '
            'rank-1 swap fires on the 30 lists with the largest agreed margin instead of 15 (`C2_CAP` of arm a).',
            'The first 15 swaps gained 0.004 on the public board. The cap of 15 comes from the author\'s probe design, not from a search for '
            'the best cap, so lists 16–30 may still be net right. Each of them is a change of rank 1: worth ±0.004 per public molecule.',
            'Against v152e-nr1-base (0.531): the difference is the net of lists 16–30.', LOG_BASE % '0')
    return _write(nb, name, dict(change="swap cell: C2_CAP of arm a 15 -> 30 (1 constant)"))


def build_ab():
    nb = _clean(load_base())
    c = src(nb['cells'][I_C2])
    nb['cells'][I_C2]['source'] = _replace_once(c, AB_OLD, AB_NEW, 'ab')
    compile(nb['cells'][I_C2]['source'], 'c2', 'exec')
    name = 'v152e-nr1-ab'
    _header(nb, name, 'the public 0.531 notebook with the swap also on lists that ICE/GL did score — a probe',
            'The public notebook "CASMI26 LB 0.531 | Neural Rank-1 Swap" (Saner Turhaner, Apache 2.0), version 1, with one line changed: its second '
            'arm is switched on as well. The public notebook swaps rank 1 only on lists that ICEBERG and GLACIER could not score (arm a, 15 lists); '
            'arm b applies the same rule (all four neural scorers put a same-formula candidate above the leader, and the six-scorer margin is '
            'positive) to lists they did score, for the 15 lists with the largest margin. The author\'s code for arm b is used as it is; in the '
            'public notebook it runs for the log only.',
            'Lists that ICE/GL score are most of the board, and in the weak group none of the scorers is used at all. A caution from the public '
            'commit log: with the library guard open the rule fired on 5 of 10 library-matched lists, where the leader is almost surely right, '
            'so everything rests on the margin ranking and the library guard. A real test in both directions: ±0.004 per public molecule.',
            'Against v152e-nr1-base (0.531): the difference is the net of arm b\'s swaps.', LOG_BASE % '5')
    return _write(nb, name, dict(change="swap cell: arm b live in addition to arm a (1 line)"))


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    which = sys.argv[1:] or ['base', 'a30', 'ab']
    for w in which:
        {'base': build_base, 'a30': build_a30, 'ab': build_ab}[w]()
