"""v157e-nr1-k1lock and v158e-nr1-k1lock-l15: two probes on our 0.532 notebook (v156e-nr1-k1f).

v156e-nr1-k1f = public 0.531 notebook + the fusion over the whole top 25 with rank 1 free (public "k1f" step): 0.532.
Against the public cell that step changes two things inside the leader's formula group: (a) the leader can lose rank 1,
(b) the other members are ordered with the leader inside the z-scores (the public lock removes the leader first, which
freezes groups that are left with two members and gives the 1/rank prior more weight in larger ones).

v157e-nr1-k1lock: (b) without (a). The fusion runs over the whole top 25 exactly as in v156e, then rank 1 is put back;
the other candidates keep the fusion's order. Reading against v156e (0.532): same = the gain is in (b) and rank 1 can
stay locked (fewer rank-1 changes on private); higher = the rank-1 moves of k1f lose; lower = the gain is in (a).

v158e-nr1-k1lock-l15: v157e + all scorer weights x 1.5 (sum 1.0 -> 1.5). The public "fuse75" notebook did this on the
two-scorer, rank-1-locked 0.522 code (0.5/0.5 -> 0.75/0.75) and read 0.523; the six-scorer notebooks kept sum 1.0.
Reading against v157e.
"""
import os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import make_v150 as M0  # noqa: E402
import make_v152 as M2  # noqa: E402
import make_v156 as M6  # noqa: E402
from nbinfo import src  # noqa: E402

B = M0.BASES['h1n1']
NOTE = "# ours (v157e): this stored cell was unpacked, changed in the lines marked 'ours (v15', and packed again (same wrapper).\n"

LOCK_OLD = "                _reord = [_top25[i] for i in _order]\n"
LOCK_NEW = ("                _order = [0] + [int(i) for i in _order if int(i) != 0]      # ours (v157e-k1lock): rank 1 is put back; the others keep the order of the fusion over the whole list\n"
            + LOCK_OLD)
L15_OLD = "            # ours (v156e-k1f): rank 1 is not locked in the fusion;"
L15_NEW = ("            _lams = [1.5 * _x for _x in _lams]      # ours (v158e-l15): every scorer weight x 1.5 (sum 1.0 -> 1.5), as the public 'fuse75' step did for two scorers\n"
           + L15_OLD)


def edit_lock(body):
    body = M6.edit_late(body)
    return M2._replace_once(body, LOCK_OLD, LOCK_NEW, 'lock')


def edit_lock_l15(body):
    body = edit_lock(body)
    return M2._replace_once(body, L15_OLD, L15_NEW, 'l15')


def _build(name, edit, title, what, why, read, change):
    nb = M2._clean(M2.load_base())
    packed = M0.repack(src(nb['cells'][M2.I_LATE]), B, edit)
    assert packed.startswith(M0.NOTE)
    nb['cells'][M2.I_LATE]['source'] = NOTE + packed[len(M0.NOTE):]
    log = ('`[e160_0524_strat_k1_6p_h1n1] {… "status": "applied", … "n_5p_reranked": N, "n_5p_r1_moved": 0, … "errors": 0 …}` (rank 1 never moves in the '
           'fusion here), `[strat] applied: {"group": "weak", …}`, then `[c2a] commit dry run ok (submission.csv unchanged): would fire 0 | …` and the '
           'last line `{\'tag\': \'1202-casmi-exact-v66ag-376615142\', \'rows\': 400, …}`.')
    M2._header(nb, name, title, what, why, read, log)
    return M2._write(nb, name, dict(change=change))


def build_lock():
    return _build('v157e-nr1-k1lock', edit_lock,
                  'our 0.532 notebook with rank 1 put back after the whole-list fusion — a probe',
                  'The public notebook "CASMI26 LB 0.531 | Neural Rank-1 Swap" (Saner Turhaner, Apache 2.0), version 1, with the six-scorer fusion '
                  'run over the whole top 25 (the three code lines of the public "k1f" notebooks, as in our v156e-nr1-k1f = 0.532) and one more '
                  'line: after the fusion rank 1 is put back, the other candidates keep the fusion\'s order. The late cell was unpacked, changed in '
                  'the lines marked `ours (v15`, and packed again. Every other cell, the swap cell included, is the public notebook\'s byte for byte.',
                  'v156e gained +0.001 over the public notebook. The whole-list fusion changes two things inside the leader\'s formula group: the '
                  'leader can lose rank 1, and the other members are ordered with the leader inside the statistics (the public lock removes the '
                  'leader first). This notebook keeps the second and drops the first.',
                  'Against v156e-nr1-k1f (0.532): the same score = the gain comes from the ordering below rank 1, and this version is the safer pick '
                  '(no extra rank-1 changes); higher = the rank-1 moves of v156e lose; 0.531 = the gain comes from the rank-1 moves.',
                  'late cell: whole-list fusion as in v156e (3 public code lines) + rank 1 put back (1 line)')


def build_lock_l15():
    return _build('v158e-nr1-k1lock-l15', edit_lock_l15,
                  'v157e-nr1-k1lock with every scorer weight × 1.5 — a probe',
                  'v157e-nr1-k1lock (public 0.531 notebook + whole-list fusion with rank 1 put back) with one more line: every scorer weight of the '
                  'fusion is multiplied by 1.5 (their sum 1.0 → 1.5; the 1/rank prior keeps weight 1). The late cell was unpacked, changed in the '
                  'lines marked `ours (v15`, and packed again. Every other cell is the public notebook\'s byte for byte.',
                  'The public "fuse75" notebook did the same on the two-scorer, rank-1-locked 0.522 code (weights 0.5 / 0.5 → 0.75 / 0.75) and read '
                  '0.523. The six-scorer notebooks kept the sum at 1.0; nobody has shown this step on six scorers. Rank 1 does not move in the '
                  'fusion here, so the change acts on ranks 2–25 only.',
                  'Against v157e-nr1-k1lock: higher = the scorers deserve more weight against the prior; the same or lower = closed.',
                  'late cell: v157e + scorer weights x 1.5 (1 line)')


if __name__ == '__main__':
    build_lock()
    build_lock_l15()
