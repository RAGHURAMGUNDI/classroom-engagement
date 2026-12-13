"""Extract members of a >4 GB zip whose central directory stores 32-bit file offsets (no zip64):
the offsets wrap around every 4 GiB. Members are stored in order, so each time an offset drops
below the previous one, 4 GiB is added. Every extracted member is checked against its CRC-32.

    python benchmarks/fix_zip_extract.py archive.zip outdir [substring ...]
"""
import sys
import zipfile
import zlib

path, out, keys = sys.argv[1], sys.argv[2], sys.argv[3:]
z = zipfile.ZipFile(path)
wrap, prev = 0, -1
infos = sorted(z.infolist(), key=lambda i: i.header_offset) if False else z.infolist()
for zi in infos:
    off = zi.header_offset + wrap * (1 << 32)
    if off < prev:
        wrap += 1
        off += 1 << 32
    zi.header_offset = off
    prev = off
n = bad = 0
for zi in infos:
    if keys and not any(k in zi.filename for k in keys):
        continue
    if zi.is_dir():
        continue
    z.extract(zi, out)                         # zipfile verifies the CRC while reading
    n += 1
print(f"extracted {n} members, offset wraps: {wrap}")
