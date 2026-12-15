import json, sys, hashlib
def src(c):
    s = c.get('source', '')
    return ''.join(s) if isinstance(s, list) else s
def load(p):
    return json.load(open(p, encoding='utf-8'))
def digest(nb):
    h = hashlib.sha256()
    for c in nb['cells']:
        h.update(c['cell_type'].encode()); h.update(b'\0'); h.update(src(c).encode()); h.update(b'\1')
    return h.hexdigest()
if __name__ == '__main__':
    for p in sys.argv[1:]:
        nb = load(p)
        cells = nb['cells']
        nout = sum(len(c.get('outputs', [])) for c in cells if c['cell_type'] == 'code')
        print(p.split('/')[-2] + '/' + p.split('/')[-1], 'cells', len(cells), 'outputs', nout, 'digest', digest(nb)[:16],
              'bytes_src', sum(len(src(c).encode()) for c in cells))
