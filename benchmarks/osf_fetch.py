"""List an OSF project's files (and its components') and download a small, even sample of videos.

Used for OUC-CGE (Ocean University of China classroom group engagement, OSF node brd2c, CC BY 4.0).
Writes the listing (paths and sizes only) so the run can be reproduced. Downloads go outside the repo.

    python benchmarks/osf_fetch.py --node brd2c --dest /mnt/ouc --per-level 10 --listing results/osf_listing.json
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import time
import urllib.request

API = "https://api.osf.io/v2"
VIDEO = re.compile(r"\.(mp4|avi|mov|mkv)$", re.I)
LEVEL = re.compile(r"(?<![a-z])(low|medium|middle|mid|high)(?![a-z])", re.I)


def get(url):
    for i in range(5):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return json.load(r)
        except Exception as e:  # noqa: BLE001
            print("retry", url, e, flush=True)
            time.sleep(2 * (i + 1))
    raise RuntimeError(url)


def paged(url):
    while url:
        d = get(url)
        yield from d.get("data", [])
        url = (d.get("links") or {}).get("next")


def walk(url, prefix=""):
    for it in paged(url):
        a = it["attributes"]
        path = f"{prefix}/{a['name']}"
        if a["kind"] == "folder":
            rel = it["relationships"]["files"]
            href = (rel.get("related") or {}).get("href") or rel["links"]["related"]["href"]
            yield from walk(href, path)
        else:
            yield {"path": path, "size": a.get("size"), "download": it["links"].get("download")}


def nodes(node):
    yield node
    for ch in paged(f"{API}/nodes/{node}/children/"):
        yield from nodes(ch["id"])


def level_of(path):
    m = LEVEL.findall(path)
    if not m:
        return None
    v = m[-1].lower()
    return "medium" if v in ("middle", "mid") else v


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--node", required=True)
    ap.add_argument("--dest", required=True)
    ap.add_argument("--per-level", type=int, default=0, help="videos to download per engagement level; 0 = list only")
    ap.add_argument("--listing", required=True)
    ap.add_argument("--archives", nargs="*", default=[],
                    help="regexes of .zip archives to download and unpack (videos are inside archives)")
    ap.add_argument("--keep-per-level", type=int, default=0,
                    help="after unpacking, keep this many clips per level, evenly spaced; delete the rest")
    a = ap.parse_args(argv)

    info = {"node": a.node, "nodes": {}}
    files = []
    for n in nodes(a.node):
        meta = get(f"{API}/nodes/{n}/?embed=license")["data"]
        lic = (((meta.get("embeds") or {}).get("license") or {}).get("data") or {}).get("attributes", {})
        info["nodes"][n] = {"title": meta["attributes"]["title"], "public": meta["attributes"].get("public"),
                            "license": lic.get("name")}
        print(n, info["nodes"][n], flush=True)
        for f in walk(f"{API}/nodes/{n}/files/osfstorage/"):
            f["node"] = n
            files.append(f)
    vids = [f for f in files if VIDEO.search(f["path"])]
    info["n_files"], info["n_videos"] = len(files), len(vids)
    info["total_bytes"] = sum(f["size"] or 0 for f in files)
    by_level = {}
    for v in vids:
        by_level.setdefault(level_of(v["path"]) or "unknown", []).append(v)
    info["videos_by_level"] = {k: len(v) for k, v in by_level.items()}
    info["files"] = [{"path": f["path"], "size": f["size"], "node": f["node"]} for f in files]
    os.makedirs(os.path.dirname(a.listing) or ".", exist_ok=True)
    json.dump(info, open(a.listing, "w"), indent=1)
    print(json.dumps({k: v for k, v in info.items() if k != "files"}, indent=1))
    for f in files[:60]:
        print(f["size"], f["path"])

    if a.archives:
        for f in files:
            if not f["path"].lower().endswith(".zip") or not any(re.search(r, f["path"]) for r in a.archives):
                continue
            lvl = level_of(f["path"]) or "unknown"
            d = os.path.join(a.dest, lvl)
            os.makedirs(d, exist_ok=True)
            z = os.path.join(a.dest, "_dl.zip")
            print("downloading", f["path"], f["size"], flush=True)
            subprocess.run(["curl", "-sSL", "--retry", "5", "-o", z, f["download"]], check=True)
            subprocess.run(["unzip", "-q", "-o", z, "-d", d], check=False)
            os.remove(z)
        if a.keep_per_level:
            for lvl in os.listdir(a.dest):
                vs = sorted(os.path.join(r, n) for r, _, ns in os.walk(os.path.join(a.dest, lvl))
                            for n in ns if VIDEO.search(n))
                step = max(1, len(vs) // a.keep_per_level)
                keep = set(vs[::step][: a.keep_per_level])
                for v in vs:
                    if v not in keep:
                        os.remove(v)
                print(lvl, "clips unpacked:", len(vs), "kept:", len(keep), flush=True)
        return
    if a.per_level <= 0:
        return
    for lvl, vs in sorted(by_level.items()):
        vs = sorted(vs, key=lambda f: f["path"])
        step = max(1, len(vs) // a.per_level)
        for f in vs[::step][: a.per_level]:
            dst = os.path.join(a.dest, lvl, f["path"].strip("/").replace("/", "__"))
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            subprocess.run(["curl", "-sSL", "--retry", "5", "-o", dst, f["download"]], check=True)
    print("downloaded:", sum(len(fs) for _, _, fs in os.walk(a.dest)))


if __name__ == "__main__":
    main()
