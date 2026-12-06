"""Extract selected members of a remote .zip with a few HTTP range requests.

Reads the central directory from the end of the file, works out which byte spans
hold the wanted members, downloads those spans (merging neighbours) into a sparse
local file and lets zipfile extract from it.  Useful when a mirror is slow per
request but fine per byte (e.g. NeRF-Synthetic as one 1.3 GB zip).

usage: python scripts/fetch_zip_members.py URL OUTDIR PATTERN [PATTERN ...]
  e.g. ... https://huggingface.co/datasets/XayahHina/nerf_synthetic/resolve/main/nerf_synthetic.zip \
           data 'nerf_synthetic/lego/*' 'nerf_synthetic/chair/*'
"""
import fnmatch
import os
import struct
import sys
import tempfile
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed

CHUNK = 4 << 20      # small ranges survive flaky proxies better
PARALLEL = 8


def _retry(fn, what, tries=10):
    for k in range(tries):
        try:
            return fn()
        except Exception as e:                                  # network hiccups: back off and retry
            if k == tries - 1:
                raise
            wait = min(60, 5 * 2 ** k)
            print(f"  {what}: {type(e).__name__}: {e} -- retry in {wait}s", flush=True)
            time.sleep(wait)


def http_range(url, start, end):
    def get():
        req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}", "User-Agent": "o3dgs"})
        with urllib.request.urlopen(req, timeout=300) as r:
            data = r.read()
        if len(data) != end - start + 1:
            raise IOError(f"short range read {start}-{end}: {len(data)}")
        return data
    return _retry(get, f"range {start}-{end}")


def total_size(url):
    def get():
        req = urllib.request.Request(url, headers={"Range": "bytes=0-0", "User-Agent": "o3dgs"})
        with urllib.request.urlopen(req, timeout=300) as r:
            return int(r.headers["Content-Range"].split("/")[-1])
    return _retry(get, "size")


def main():
    url, outdir, pats = sys.argv[1], sys.argv[2], sys.argv[3:]
    size = total_size(url)
    tail_len = min(size, 1 << 20)
    tail = http_range(url, size - tail_len, size - 1)
    # Zip64 EOCD locator / record or plain EOCD
    i = tail.rfind(b"PK\x05\x06")
    cd_size, cd_off = struct.unpack("<II", tail[i + 12:i + 20])
    j = tail.rfind(b"PK\x06\x07")
    if j >= 0 and (cd_off == 0xFFFFFFFF or cd_size == 0xFFFFFFFF):
        z64_off = struct.unpack("<Q", tail[j + 8:j + 16])[0]
        rec = tail[z64_off - (size - tail_len):]
        cd_size, cd_off = struct.unpack("<QQ", rec[40:56])
    with tempfile.NamedTemporaryFile(suffix=".zip", delete=False) as tf:
        sparse = tf.name
    try:
        with open(sparse, "wb") as f:
            f.truncate(size)
            f.seek(size - tail_len)
            f.write(tail)
            if cd_off < size - tail_len:                  # central directory larger than the tail
                f.seek(cd_off)
                f.write(http_range(url, cd_off, size - tail_len - 1))
        zf = zipfile.ZipFile(sparse)
        infos = sorted(zf.infolist(), key=lambda z: z.header_offset)
        bounds = [z.header_offset for z in infos] + [cd_off]
        want = [k for k, z in enumerate(infos) if any(fnmatch.fnmatch(z.filename, p) for p in pats)]
        if not want:
            sys.exit("no member matches " + " ".join(pats))
        spans = []
        for k in want:
            s, e = bounds[k], bounds[k + 1] - 1
            if spans and s <= spans[-1][1] + 1:              # merge only adjacent members
                spans[-1][1] = max(spans[-1][1], e)
            else:
                spans.append([s, e])
        nbytes = sum(e - s + 1 for s, e in spans)
        print(f"{len(want)} members, {len(spans)} ranges, {nbytes / 1e6:.1f} MB of {size / 1e6:.1f} MB", flush=True)
        chunks = [(a, min(e, a + CHUNK - 1)) for s, e in spans for a in range(s, e + 1, CHUNK)]
        done = 0
        with open(sparse, "r+b") as f, ThreadPoolExecutor(PARALLEL) as ex:
            futs = {ex.submit(http_range, url, a, b): (a, b) for a, b in chunks}
            for fu in as_completed(futs):
                a, b = futs[fu]
                f.seek(a)
                f.write(fu.result())
                done += b - a + 1
                print(f"  {done / 1e6:8.1f} / {nbytes / 1e6:.1f} MB", flush=True)
        zf = zipfile.ZipFile(sparse)
        for k in want:
            zf.extract(infos[k], outdir)
        print("extracted to", outdir)
    finally:
        os.remove(sparse)


if __name__ == "__main__":
    main()
