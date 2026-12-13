"""Extract a large zip whose central-directory offsets are unusable (WILDTRACK_dataset_full.zip:
6.8 GB written without zip64 offsets, rejected by unzip, bsdtar and Python's zipfile).

Walks the LOCAL file headers sequentially from the start of the file. Sizes and CRCs come from the
local header, or, when the local header defers them (data-descriptor flag), from the central
directory entry with the same name (each member is far below 4 GB, so those sizes are valid).
Every member is checked against its CRC-32.

    python benchmarks/fix_zip_extract.py archive.zip outdir [substring ...]
"""
import os
import struct
import sys
import zipfile
import zlib

LOCAL = b"PK\x03\x04"
DESC = b"PK\x07\x08"


def central_sizes(path):
    try:
        z = zipfile.ZipFile(path)
        return {i.filename: (i.compress_size, i.file_size, i.CRC) for i in z.infolist()}
    except Exception as e:  # central directory unreadable: rely on local headers only
        print("central directory not readable:", e)
        return {}


def main():
    path, out, keys = sys.argv[1], sys.argv[2], sys.argv[3:]
    cd = central_sizes(path)
    size = os.path.getsize(path)
    n = skipped = 0
    with open(path, "rb") as f:
        pos = 0
        while pos < size - 30:
            f.seek(pos)
            hdr = f.read(30)
            if hdr[:4] != LOCAL:
                # resynchronise: look for the next local header (end of data reached = central directory)
                f.seek(pos)
                buf = f.read(1 << 20)
                k = buf.find(LOCAL, 1)
                if hdr[:4] in (b"PK\x01\x02", b"PK\x06\x06", b"PK\x05\x06") or k < 0:
                    break
                pos += k
                continue
            (_, _, flags, method, _, _, crc, csize, usize, nlen, elen) = struct.unpack("<4sHHHHHIIIHH", hdr)
            name = f.read(nlen).decode("utf-8", "replace")
            extra = f.read(elen)
            data_start = pos + 30 + nlen + elen
            if (flags & 0x08) or csize in (0, 0xFFFFFFFF):
                if name in cd:
                    csize, usize, crc = cd[name]
                elif csize == 0xFFFFFFFF:          # zip64 extra field
                    i = 0
                    while i + 4 <= len(extra):
                        hid, hsz = struct.unpack("<HH", extra[i:i + 4])
                        if hid == 1:
                            usize, csize = struct.unpack("<QQ", extra[i + 4:i + 20])
                        i += 4 + hsz
            want = (not keys or any(k in name for k in keys)) and not name.endswith("/")
            if want:
                f.seek(data_start)
                raw = f.read(csize)
                data = zlib.decompress(raw, -15) if method == 8 else raw
                if zlib.crc32(data) & 0xFFFFFFFF != crc:
                    raise SystemExit(f"CRC mismatch in {name}")
                dst = os.path.join(out, name)
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                with open(dst, "wb") as g:
                    g.write(data)
                n += 1
            else:
                skipped += 1
            pos = data_start + csize
            if flags & 0x08:                       # optional descriptor after the data
                f.seek(pos)
                sig = f.read(4)
                if sig == DESC:
                    f.seek(pos + 16)
                    nxt = f.read(4)
                    pos += 16 if nxt[:2] == b"PK" else 24
                else:
                    f.seek(pos + 12)
                    nxt = f.read(4)
                    pos += 12 if nxt[:2] == b"PK" else 20
    print(f"extracted {n} members (CRC-checked), skipped {skipped}")


if __name__ == "__main__":
    main()
