"""v150e: the public 0.526 notebooks (Mr.Liang, Apache 2.0) + our lines.

Bases (read as data only, never executed here):
  att/pub526_e160_h1n1/run.ipynb   "CASMI e160 0524 STRAT KEEP1 6P H1N1"   (version 1 of 2, the scored one, public 0.526)
  att/pub526_e159_as355/run.ipynb  "CASMI e159 0524 STRAT KEEP1 6P AS355"  (public 0.526)
They are the public 0.524 notebook (Omer Faruk Merey) with its overlay / AN2 / ICE+GL cells replaced by ONE cell that
adds four forward-fragmentation scorers (V10, V9, V7-CrossPhys, V11) to ICEBERG+GLACIER and fuses ranks 2-25 with rank 1
fixed. That cell is stored packed (zlib + base64); here it is unpacked, edited in the named lines, and packed again.

Variants
  base   : the public notebook, every code cell byte for byte (our header is prepended to the first markdown cell)
  k2ol   : + rank 2 fixed in the fusion as well (1 line) + the overlay keeps rank 2 where it keeps the leader (1 line)
           + two flags in the cell's own audit line (so the commit log shows that our lines are in)
  k2ol-s : k2ol with the analog rank-2 insert off (1 line)
"""
import base64, copy, hashlib, json, os, re, sys, zlib

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from nbinfo import load, src, digest  # noqa: E402

OUT = os.path.join(ROOT, 'build')
KAGGLE_SOURCE_LIMIT = 1_000_000
# Public repo: build() of this module needs two older public notebooks that are not included (att/...); the other
# builders use only unpack() / repack() and the 'h1n1' wrapper names below.
BASES = {
    'h1n1': dict(path=os.path.join(ROOT, 'att', 'pub526_e160_h1n1', 'run.ipynb'), sha='5cb2d61922ceb4bf', tag='e160_0524_strat_k1_6p_h1n1',
                 var='_E160_CELL35_Z', mod='_e160', title='CASMI e160 0524 STRAT KEEP1 6P H1N1', pol='H1N1'),
    'as355': dict(path=os.path.join(ROOT, 'att', 'pub526_e159_as355', 'run.ipynb'), sha='bc996cd984118f57', tag='e159_0524_strat_k1_6p_as355',
                  var='_E159_CELL35_Z', mod='_e159', title='CASMI e159 0524 STRAT KEEP1 6P AS355', pol='AS355'),
}
I_ANALOG, I_TIER, I_AGREE, I_SNAP, I_LATE, I_WEAK, I_STRAT, I_PROOF = 32, 33, 34, 35, 36, 37, 38, 39

# ---- ours, fusion: rank 2 stays as well (the line confirmed on three bases, here on top of the public leader lock) ----
K2_OLD = "                _reord = [_top25[0]] + [_rest[i] for i in _order]\n"
K2_NEW = ("                _order = [0] + [int(i) for i in _order if int(i) > 0]      # ours (v150e): rank 2 stays as well, the fusion re-orders ranks 3-25\n"
          "                _reord = [_top25[0]] + [_rest[i] for i in _order]\n")
# ---- ours, overlay: no leader swap -> rank 2 stays as well (the line confirmed on two bases) ----
OV_OLD = "            _ord_fc = _fc_evidence_order(_rows_fc, _neutral_masses.get(_mid), None, lock_r1=False, is_virt=None, w_spec=0.0)\n"
OV_NEW = (OV_OLD +
          "            if _ord_fc[0] == 0: _ord_fc = [0, 1] + [j for j in _ord_fc if j > 1]      # ours (v150e): no leader swap -> rank 2 stays as well\n")
# ---- ours, audit flags (log only) ----
AU_OLD = "        'force_lock_r1': _FORCE_LOCK_R1, 'step6_keep1': True,\n"
AU_NEW = "        'force_lock_r1': _FORCE_LOCK_R1, 'step6_keep1': True, 'ours_keep2': True, 'ours_overlay_line': True,      # ours (v150e): log only\n"
AU_NEW_S = "        'force_lock_r1': _FORCE_LOCK_R1, 'step6_keep1': True, 'ours_keep2': True, 'ours_overlay_line': True, 'ours_an2_off': True,      # ours (v150e): log only\n"
# ---- ours, analog rank-2 insert off (-s variants) ----
# (switching off where the candidates are read keeps the analog out of the scorers' candidate pool too)
S_OLD = "        if _an2_p.is_file():\n"
S_NEW = "        if False and _an2_p.is_file():      # ours (v150e-s): the analog rank-2 insert is off (not read, not scored, not inserted)\n"

CREDIT = ('Credits for the notebook below: Mr.Liang (this notebook: the six-scorer fusion with rank 1 fixed and its five scorer '
          'datasets), Omer Faruk Merey (the late stages by molecule group), koushikrudra (the analog rank-2 insert), José Pedro Solano '
          '(V66AG), dennis6886 (the reproduction), Kydyrbek Kozykorpesh (overlay + ICE+GL combination), adityaraj0612 and '
          'ahmedberatozer (ICE + GL), Ishan Karnick (virtual tier, parent-spectrum evidence, the weak group), the "From Peaks to '
          'Structures" base.')

INPUTS = ('**Inputs (25, all attached in the file — the public 0.526 notebook\'s own).** The 20 of our v147–v149 notebooks (the '
          'competition; the 16 public datasets of the 0.521 notebook; the "CASMI26 scorer train v80" notebook output; `casmi26-iceberg` '
          'and `casmi26-glacier`) and Mr.Liang\'s five scorer datasets: "CASMI26 Scorer V10 FwdFrag GPS Rearrange", "CASMI26 Scorer V11 '
          'MultiSpec IsomerCrossPhys GPS", "CASMI26 Scorer V7 CrossPhys", "CASMI26 Scorer V7-XInst (Cross-Inst + 2D GNN)" and '
          '"casmi26-scorer-v9-fwdfrag". All five are required: the cell stops in the commit run if a checkpoint is missing. '
          'GPU T4 x2, internet off.')

NOTE = "# ours (v150e): this stored cell was unpacked, changed in the lines marked 'ours (v150e', and packed again (same wrapper).\n"


def _replace_once(s, old, new, what):
    assert s.count(old) == 1, (what, s.count(old))
    return s.replace(old, new)


def pack_re(b):
    return re.compile(r"^(?P<head>.*?\n%s = ')(?P<payload>[A-Za-z0-9+/=]+)(?P<tail>'\nexec\(compile\(%s_z\.decompress\(%s_b64\.b64decode\(%s\)\)\.decode\('utf-8'\), '%s\.py', 'exec'\), globals\(\)\)\n?)$"
                      % (b['var'], b['mod'], b['mod'], b['var'], b['tag']), re.S)


def unpack(cell_src, b):
    m = pack_re(b).match(cell_src)
    assert m, 'late cell layout changed'
    return m, zlib.decompress(base64.b64decode(m.group('payload'))).decode('utf-8')


def repack(cell_src, b, edit):
    m, body = unpack(cell_src, b)
    new = edit(body)
    assert new != body
    compile(new, 'late', 'exec')
    payload = base64.b64encode(zlib.compress(new.encode('utf-8'), 9)).decode('ascii')
    out = NOTE + m.group('head') + payload + m.group('tail')
    _, chk = unpack(out[len(NOTE):], b)
    assert chk == new
    return out


def edit_k2ol(body, an2_off=False):
    body = _replace_once(body, K2_OLD, K2_NEW, 'k2')
    body = _replace_once(body, OV_OLD, OV_NEW, 'ov')
    body = _replace_once(body, AU_OLD, AU_NEW_S if an2_off else AU_NEW, 'audit')
    if an2_off:
        body = _replace_once(body, S_OLD, S_NEW, 'an2')
    return body


def load_base(key):
    b = BASES[key]
    nb = load(b['path'])
    assert digest(nb).startswith(b['sha']), digest(nb)
    assert len(nb['cells']) == 40
    heads = {I_ANALOG: 'import collections, json, math, os, time', I_TIER: '# Upstream V66AG code cell 31', I_AGREE: 'import collections, json, math, os, time',
             I_SNAP: '# ours: snapshot of the answer lists', I_LATE: '# Cell 36: ' + b['tag'], I_WEAK: '# ===== Ours: the weak group (helper)',
             I_STRAT: '# ===== Ours (STRAT): the late stages by molecule group', I_PROOF: 'import csv as _v66ag_csv'}
    for i, h in heads.items():
        assert src(nb['cells'][i]).startswith(h), (i, src(nb['cells'][i])[:60])
    _, body = unpack(src(nb['cells'][I_LATE]), b)
    assert ("_TAG = '%s'" % b['tag']) in body and ("'gl_policy': '%s'" % b['pol']) in body
    return nb, b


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
    assert len(kg['dataSources']) == 25 and kg['isInternetEnabled'] is False
    kg.setdefault('dockerImageVersionId', 31523)        # the image of all our v143-v149 runs; same Python / torch as the public 0.526 run
    return out


def _header(nb, name, title, what, why, read, log):
    c0 = nb['cells'][0]
    assert c0['cell_type'] == 'markdown'
    c0['source'] = ('## %s · %s\n\n**What it is.** %s %s\n\n**Why.** %s\n\n**Reading the score.** %s\n\n'
                    '**Log (commit run).** %s\n\n%s\n\n---\n\n' % (name, title, what, CREDIT, why, read, log, INPUTS)) + c0['source']


def _write(nb, name, b, meta):
    nb['metadata']['casmi'] = dict(build=name, base='public "%s" (Mr.Liang), the scored run of Dec 5, the user\'s download of Dec 6' % b['title'],
                                   base_cells_sha256=digest(load(b['path'])), **meta)
    path = os.path.join(OUT, 'casmi26-%s.ipynb' % name)
    raw = json.dumps(nb, indent=1, ensure_ascii=False)
    n = sum(len(src(c).encode('utf-8')) for c in nb['cells'])
    assert n < 0.97 * KAGGLE_SOURCE_LIMIT, n
    assert len(raw.encode('utf-8')) < KAGGLE_SOURCE_LIMIT, len(raw.encode('utf-8'))
    with open(path, 'w', encoding='utf-8') as f:
        f.write(raw)
    print('%-34s cells %d  source %d B  file %d B  sha %s' % (name, len(nb['cells']), n, len(raw.encode('utf-8')),
                                                             hashlib.sha256(raw.encode('utf-8')).hexdigest()[:16]))
    return path


def build_base(key='h1n1'):
    nb, b = load_base(key)
    nb = _clean(nb)
    name = 'v150e-6p-%s-base' % key
    _header(nb, name, 'the public 0.526 notebook, code unchanged — the floor',
            'The public notebook "%s" (Mr.Liang, Apache 2.0), every code cell byte for byte.' % b['title'],
            'A plain copy holds our place in the block of its forks (the board lists equal scores in the order they were reached), checks that the notebook '
            'reproduces on this account (it runs four more scorers than the 0.524 notebook, so session time matters), and is the reference for the variants.',
            'Should read 0.526.',
            '`[%s] {… "status": "applied", … "n_v10_scored": 12, "n_v9_scored": 12, "n_cp_scored": 12, "n_v11_scored": 12, … "errors": 0 …}`, '
            'then `[strat] applied: {"group": "weak", …}` and the last line `{\'tag\': \'1202-casmi-exact-v66ag-376615142\', \'rows\': 400, …}`.' % b['tag'])
    return _write(nb, name, b, dict(change='none (header only)'))


def build_k2ol(key='h1n1', an2_off=False):
    nb, b = load_base(key)
    nb = _clean(nb)
    nb['cells'][I_LATE]['source'] = repack(src(nb['cells'][I_LATE]), b, lambda t: edit_k2ol(t, an2_off=an2_off))
    name = 'v150e-6p-%s-k2ol%s' % (key, '-s' if an2_off else '')
    what = ('The public notebook "%s" (Mr.Liang, Apache 2.0) with our two lines inside its late-stage cell: rank 2 fixed in the six-scorer '
            'fusion as well (the public cell fixes rank 1), and the overlay keeping rank 2 where it keeps the leader%s. That cell is stored '
            'packed; it was unpacked, changed in the lines marked `ours (v150e`, and packed again.'
            % (b['title'], '; the analog rank-2 insert is switched off (one more line)' if an2_off else ''))
    why = ('On the ICE+GL fusion these two lines gained on every base we tried (0.521 → 0.523 → 0.524/0.525, and 0.524 → 0.525 on the '
           'public 0.524 notebook). Here the fusion has six scorers instead of two, so rank 2 may be judged better than before: this is a '
           'test, not a sure gain.' + (' With rank 2 fixed, nothing judges the inserted analog, so it is left out.' if an2_off else ''))
    read = 'Against the plain copy v150e-6p-%s-base (public 0.526).' % key
    log = ('`[%s] {… "status": "applied", … "ours_keep2": true, "ours_overlay_line": true%s, … "n_v10_scored": 12, … "errors": 0 …}`, then '
           '`[strat] applied: {"group": "weak", …}` and the last line `{\'tag\': \'1202-casmi-exact-v66ag-376615142\', \'rows\': 400, …}`.'
           % (b['tag'], ', "ours_an2_off": true' if an2_off else ''))
    _header(nb, name, 'the public 0.526 notebook (%s) + rank 2 fixed in the fusion + the overlay line%s — a candidate'
            % (b['pol'], ', analog insert off' if an2_off else ''), what, why, read, log)
    return _write(nb, name, b, dict(change='late cell: fusion keeps rank 2 as well (1 line); overlay line (1 line); audit flags (1 line)'
                                    + ('; analog rank-2 insert off (1 line)' if an2_off else '')))


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    build_base('h1n1')
    build_k2ol('h1n1')
    build_k2ol('as355')
    build_k2ol('h1n1', an2_off=True)
