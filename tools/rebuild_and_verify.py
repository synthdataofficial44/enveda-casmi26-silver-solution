"""Rebuild every notebook from the public base notebook and check it byte for byte.

    python3 tools/rebuild_and_verify.py

1. In a temporary copy of the repo, the builders are run in order. Each one patches the public 0.531 notebook
   (third_party/sanpier/...) with exact-match edits and writes its notebooks into build/.
2. Every notebook written is compared with the SHA-256 in notebooks/SHA256SUMS. The notebooks shipped in notebooks/
   are the files that were submitted to Kaggle, so a match means the builders reproduce the submissions exactly.
3. The tests run against the rebuilt notebooks: test_v165 / test_v167 (the Iter17 calling cell) and test_v174
   (the W3 cell on a stub world; needs pandas, pyarrow and RDKit, and is skipped without them).

The builders and test_v165 / test_v167 use the standard library only. Nothing in the repo itself is changed.
"""
import hashlib, importlib.util, os, shutil, subprocess, sys, tempfile, time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BUILDERS = ['make_v152', 'make_v156', 'make_v157', 'make_v165', 'make_v167', 'make_v174']
TESTS = [('test_v165', []), ('test_v167', []), ('test_v174', ['pandas', 'pyarrow', 'rdkit'])]


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def expected():
    out = {}
    with open(os.path.join(REPO, 'notebooks', 'SHA256SUMS'), encoding='utf-8') as f:
        for line in f:
            if line.strip() and not line.startswith('#'):
                parts = line.split()
                out[parts[1]] = (parts[0], len(parts) > 2 and parts[2] == 'shipped')
    return out


def main():
    t0 = time.time()
    exp = expected()
    problems = []
    for name, (digest, shipped) in exp.items():
        if shipped:
            p = os.path.join(REPO, 'notebooks', name)
            if not os.path.isfile(p) or sha256(p) != digest:
                problems.append('shipped notebook missing or changed: ' + name)
    print('[1] shipped notebooks: %d listed, %d problems' % (sum(s for _, s in exp.values()), len(problems)))
    tmp = tempfile.mkdtemp(prefix='casmi26_rebuild_')
    work = os.path.join(tmp, 'repo')
    shutil.copytree(REPO, work, ignore=shutil.ignore_patterns('__pycache__', 'build', '.git'))
    os.makedirs(os.path.join(work, 'build'))
    for b in BUILDERS:
        r = subprocess.run([sys.executable, '-I', os.path.join(work, 'builders', b + '.py')], cwd=work, capture_output=True, text=True)
        if r.returncode != 0:
            problems.append('builder %s failed:\n%s' % (b, (r.stdout + r.stderr)[-1500:]))
    built = {fn: sha256(os.path.join(work, 'build', fn)) for fn in sorted(os.listdir(os.path.join(work, 'build'))) if fn.endswith('.ipynb')}
    same = [fn for fn in built if fn in exp and exp[fn][0] == built[fn]]
    for fn in built:
        if fn not in exp:
            problems.append('rebuilt but not listed: ' + fn)
        elif exp[fn][0] != built[fn]:
            problems.append('rebuilt notebook differs: ' + fn)
    for fn in exp:
        if fn not in built:
            problems.append('listed but not rebuilt: ' + fn)
    print('[2] builders: %d run; notebooks rebuilt byte-identical: %d of %d listed' % (len(BUILDERS), len(same), len(exp)))
    for t, needs in TESTS:
        missing = [m for m in needs if importlib.util.find_spec(m) is None]
        if missing:
            print('[3] %-10s SKIP  needs %s' % (t, ', '.join(missing)))
            continue
        r = subprocess.run([sys.executable, '-I', os.path.join(work, 'tests', t + '.py')], cwd=tmp, capture_output=True, text=True)
        last = [l for l in (r.stdout + r.stderr).strip().split('\n') if l.strip()][-1:] or ['']
        print('[3] %-10s %s  %s' % (t, 'PASS' if r.returncode == 0 else 'FAIL', last[0][:150]))
        if r.returncode != 0:
            problems.append('%s failed:\n%s' % (t, (r.stdout + r.stderr)[-2000:]))
    shutil.rmtree(tmp, ignore_errors=True)
    for p in problems:
        print('PROBLEM: ' + p)
    print('done in %.0f s: %s' % (time.time() - t0, 'ALL OK' if not problems else '%d PROBLEMS' % len(problems)))
    return 1 if problems else 0


if __name__ == '__main__':
    sys.exit(main())
