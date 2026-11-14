import collections, re, sys
from gguf import GGUFReader, LlamaFileType

src, summary_path, table_path = sys.argv[1], sys.argv[2], sys.argv[3]
r = GGUFReader(src)

md = {}
for k in ('general.architecture','general.name','general.basename','general.size_label',
          'general.file_type','general.quantization_version'):
    fld = r.fields.get(k)
    if fld is not None:
        try: md[k] = fld.contents()
        except Exception as e: md[k] = '<unreadable: %s>' % e

rows = []
hist = collections.Counter()
by_bytes = collections.Counter()
total = 0
for t in r.tensors:
    tn = t.tensor_type.name
    nb = int(t.n_bytes)
    ne = int(t.n_elements)
    hist[tn] += 1
    by_bytes[tn] += nb
    total += nb
    rows.append((t.name, [int(d) for d in t.shape], tn, (8.0 * nb / ne) if ne else 0.0, nb))

L = []
p = L.append
p('GGUF QUANTISATION MAP')
p('file: %s' % src)
p('gguf version %s, %d tensors, %d metadata fields'
  % (r.fields['GGUF.version'].contents() if 'GGUF.version' in r.fields else '?', len(rows), len(r.fields) - 3))
for k in ('general.architecture','general.name','general.basename','general.size_label',
          'general.file_type','general.quantization_version'):
    if k in md: p('  %-30s = %s' % (k, md[k]))
ft = md.get('general.file_type')
if isinstance(ft, int):
    try: name = LlamaFileType(ft).name
    except Exception: name = 'unmapped value %d' % ft
    p('  %-30s   (llama_ftype %d = %s)' % ('', ft, name))
p('type histogram (tensor count): %s' % dict(hist.most_common()))
p('bytes by type: %s' % {k: '%.2f GiB' % (v / 2**30) for k, v in by_bytes.most_common()})
p('total tensor bytes: %.2f GiB' % (total / 2**30))
p('')
p('TYPE MAP, every tensor, blocks collapsed (a complete partition of all %d tensors):' % len(rows))
groups = collections.defaultdict(list)
for name, dims, tn, bpe, nb in rows:
    m = re.match(r'^blk\.(\d+)\.(.*)$', name)
    if m: groups[(m.group(2), tn, tuple(dims))].append(int(m.group(1)))
    else: groups[(name, tn, tuple(dims))].append(None)

def rng(ix):
    nums, parts = sorted(n for n in ix if n is not None), []
    if not nums: return ''
    s = pv = nums[0]
    for n in nums[1:]:
        if n == pv + 1: pv = n; continue
        parts.append('%d' % s if s == pv else '%d-%d' % (s, pv)); s = pv = n
    parts.append('%d' % s if s == pv else '%d-%d' % (s, pv))
    return ','.join(parts)

covered = 0
for (suffix, tn, dims), ix in sorted(groups.items()):
    covered += len(ix)
    dstr = 'x'.join(str(d) for d in dims)
    label = '%s  [one tensor]' % suffix if ix == [None] else 'blk.%s.%s  (n=%d)' % (rng(ix), suffix, len(ix))
    p("  %-8s %-18s %s" % (tn, dstr, label))
p('tensors covered by the map: %d of %d' % (covered, len(rows)))
p('')
p('full per-tensor table (%d rows): %s' % (len(rows), table_path))

text = '\n'.join(L) + '\n'
with open(summary_path, 'w') as s: s.write(text)
with open(table_path, 'w') as t:
    t.write('%-46s %-18s %-9s %10s %14s\n' % ('tensor', 'dims', 'type', 'bits/elem', 'bytes'))
    for name, dims, tn, bpe, nb in rows:
        t.write('%-46s %-18s %-9s %10.3f %14d\n' % (name, 'x'.join(str(d) for d in dims)[:18], tn, bpe, nb))
sys.stdout.write(text)
