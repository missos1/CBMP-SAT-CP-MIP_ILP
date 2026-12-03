"""Fetch the Harwell-Boeing collection from NIST's Matrix Market site.

    python download_nist.py [out_dir]        # default: dataset

For every matrix the Matrix Market file (<name>.mtx.gz) is downloaded when
NIST provides one; otherwise the original Harwell-Boeing file (e.g.
lap___25.pse.gz) is downloaded. NIST withdrew some Matrix Market versions
that were assembled wrongly (e.g. LAP 25), so those exist only as HB files.
mtx_parser.parse_file() reads both kinds.

Layout: <out_dir>/<set>/<file>. Existing files are skipped, so it can be
re-run to resume.
"""
import os
import re
import sys
import time
import urllib.request

BASE = "https://math.nist.gov"
ROOT = BASE + "/MatrixMarket/data/Harwell-Boeing/"
HEADERS = {"User-Agent": "Mozilla/5.0 (dataset download script)"}


def _get(url):
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def _page(url):
    return _get(url).decode("latin-1")


def download_all(out_dir="dataset", delay=0.2):
    index = _page(ROOT)
    sets = re.findall(r'HREF="/MatrixMarket/data/Harwell-Boeing/(\w+)/\1\.html"',
                      index)
    print(f"{len(sets)} sets")
    for s in sets:
        set_url = f"{ROOT}{s}/{s}.html"
        pages = re.findall(r'<A HREF="([\w\-]+\.html)"', _page(set_url))
        os.makedirs(os.path.join(out_dir, s), exist_ok=True)
        for p in pages:
            time.sleep(delay)
            try:
                html = _page(f"{ROOT}{s}/{p}")
                links = re.findall(r'HREF="(/pub/[^"]+\.gz)"', html)
                mm = [l for l in links if l.endswith(".mtx.gz")]
                link = (mm or links or [None])[0]
                if link is None:
                    print(f"NONE {s}/{p}: no download link")
                    continue
                target = os.path.join(out_dir, s, os.path.basename(link))
                if os.path.exists(target):
                    continue
                with open(target, "wb") as f:
                    f.write(_get(BASE + link))
            except Exception as e:
                print(f"FAIL {s}/{p}: {e}")
        print(f"done {s} ({len(pages)} matrices)")


if __name__ == "__main__":
    download_all(sys.argv[1] if len(sys.argv) > 1 else "dataset")

