"""v156e-nr1-k1f: the public 0.531 notebook (Saner Turhaner, version 1) + rank 1 free in the six-scorer fusion ("k1f").

Source of the step: the public 0.527 notebooks of the "k1f" family (ezberch's v196 / v197; "casmi26 exp475 / exp478
oz526 ... k1f fclc sdr"): Mr.Liang's 0.526 notebook with the fusion's rank-1 lock removed. The same author series reads
0.526 without it (exp473 base, exp476 / exp479 "fclc sdr") and 0.527 with it, on both GLACIER policies -> +0.001 on
0.526. The three code lines are v196's (compared here against the attached v196 file).

In the 0.531 notebook this step is not present (its base is Mr.Liang's cell with the lock). The swap cell is untouched.
A probe: the two steps both touch rank 1 on lists ICE/GL did not score, so they may overlap.
"""
import os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import make_v150 as M0  # noqa: E402
import make_v152 as M2  # noqa: E402
from nbinfo import src  # noqa: E402

B = M0.BASES['h1n1']
NOTE = "# ours (v156e): this stored cell was unpacked, changed in the lines marked 'ours (v156e', and packed again (same wrapper).\n"
V196_CELL = os.path.join(ROOT, 'third_party', 'ezberch', 'k1f_v196_cell37.txt')

K1F_OLD = ("            # True-Benchmark Verified: FUSE_KEEP1 = True (lock Rank 1 unconditionally, fuse Ranks 2-25 with 6P!)\n"
           "            if len(_top25) > 2:\n"
           "                _rest = _top25[1:]\n"
           "                _order = _gl_fuse.rerank_multi(_rest, None, [1.0 / (i + 2) for i in range(len(_rest))], _fms[1:], _sdicts, _lams, top_n=len(_rest), min_covered=2)\n"
           "                _reord = [_top25[0]] + [_rest[i] for i in _order]\n"
           "                assert _reord[0] == _top25[0]\n")
K1F_CODE = ("            if len(_top25) > 1:\n"
            "                _order = _gl_fuse.rerank_multi(_top25, None, _bscores, _fms, _sdicts, _lams, top_n=len(_top25), min_covered=2)\n"
            "                _reord = [_top25[i] for i in _order]\n")
K1F_NEW = ("            # ours (v156e-k1f): rank 1 is not locked in the fusion; the next three lines are those of the public 0.527 'k1f' notebooks (ezberch v196)\n"
           + K1F_CODE)


def edit_late(body):
    v196 = [l.strip() for l in open(V196_CELL, encoding='utf-8').read().split('\n')]
    code = [l.strip() for l in K1F_CODE.rstrip('\n').split('\n')]
    k = v196.index(code[0])
    assert v196[k:k + 3] == code and v196[k + 3] == 'else:' and v196.count(code[1]) == 1      # the lines are the public notebook's
    assert "_bscores = [1.0 / (i + 1) for i in range(len(_top25))]" in body
    return M2._replace_once(body, K1F_OLD, K1F_NEW, 'k1f')


def build():
    nb = M2._clean(M2.load_base())
    late = src(nb['cells'][M2.I_LATE])
    packed = M0.repack(late, B, edit_late)
    assert packed.startswith(M0.NOTE)
    nb['cells'][M2.I_LATE]['source'] = NOTE + packed[len(M0.NOTE):]
    name = 'v156e-nr1-k1f'
    what = ('The public notebook "CASMI26 LB 0.531 | Neural Rank-1 Swap" (Saner Turhaner, Apache 2.0), version 1, with one change in its '
            'packed late cell: the six-scorer fusion no longer locks rank 1 (it re-orders the whole top 25 with the usual 1/rank prior). '
            'These are the three code lines of the public 0.527 "k1f" notebooks (ezberch v196). The late cell was unpacked, changed in the '
            'lines marked `ours (v156e`, and packed again. Every other cell, the swap cell included, is the public notebook\'s byte for byte.')
    why = ('On Mr.Liang\'s 0.526 notebook this step reads 0.527 on both GLACIER policies (public "exp475 / exp478 … k1f" against "exp473 / '
           'exp476 / exp479" without it). The 0.531 notebook does not contain it. Unknown: both this step and the swap can change rank 1 on '
           'lists ICE/GL did not score, so their gains may overlap instead of adding.')
    read = ('Against v152e-nr1-base (0.531): 0.532–0.533 = the step adds to the swap; 0.531 = no visible change; below = the two overlap or '
            'the step loses on this base → closed.')
    log = ('`[e160_0524_strat_k1_6p_h1n1] {… "status": "applied", … "n_5p_reranked": N, "n_5p_r1_moved": K, … "errors": 0 …}` (K can now be above 0), '
           '`[strat] applied: {"group": "weak", …}`, then `[c2a] commit dry run ok (submission.csv unchanged): would fire 0 | …` and the last line '
           '`{\'tag\': \'1202-casmi-exact-v66ag-376615142\', \'rows\': 400, …}`.')
    M2._header(nb, name, 'the public 0.531 notebook + rank 1 free in the six-scorer fusion (public "k1f" step) — a probe', what, why, read, log)
    return M2._write(nb, name, dict(change='late cell: six-scorer fusion over the whole top 25, rank 1 not locked (3 code lines of the public k1f notebooks)'))


if __name__ == '__main__':
    build()
