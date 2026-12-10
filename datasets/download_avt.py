"""Download the AVT (Aortic Vessel Tree) CTA dataset from figshare and unzip it.

What it is: 56 real patient CT angiograms with outlines of the aorta and its branches
(Radl et al., Data in Brief 2022; figshare record 14806362).  Three zip files:
Dongyang (18 scans), KiTS (20 scans), Rider (18 scans).

What this script does, for each zip (smallest first):
  1. checks there is enough free disk space (it always leaves at least 10 GB free),
  2. downloads it - if the download stops, run the script again and it continues where it stopped,
  3. checks the file is exactly the one figshare published (size + MD5 checksum),
  4. unzips it into the AVT folder and checks every unzipped file,
  5. deletes the zip to save space (use --keep-zips to keep it).
Finished parts are skipped when you run it again.  Nothing outside the AVT folder is touched.

Usage (normally just double-click "DOWNLOAD AVT DATASET.bat"):
    PythonSlicer download_avt.py                    all three zips
    PythonSlicer download_avt.py --only Dongyang    just one (Dongyang, KiTS or Rider)
    PythonSlicer download_avt.py --keep-zips        keep the zip files after unzipping

Needs only Python 3 (Slicer's PythonSlicer.exe is fine) and an internet connection.
"""
import argparse
import hashlib
import http.client
import json
import os
import shutil
import socket
import ssl
import sys
import time
import urllib.error
import urllib.request
import zipfile
from datetime import datetime

ARTICLE_ID = 14806362
API_URL = "https://api.figshare.com/v2/articles/%d" % ARTICLE_ID
PAGE_URL = "https://doi.org/10.6084/m9.figshare.14806362"
USER_AGENT = "VesselPath-dataset-downloader/1.0 (python urllib)"

# The figshare record as of December 2026.  Used when figshare's file list can't be read;
# when it can be read, its sizes and checksums win.
KNOWN_FILES = [
    {"name": "Dongyang.zip", "size": 875513674, "md5": "e77e5baf54bb8bf21e168bcf9ba11a99",
     "url": "https://ndownloader.figshare.com/files/30950971"},
    {"name": "KiTS.zip", "size": 1535756397, "md5": "caf0541b72905c4a1024fcc4074f47cc",
     "url": "https://ndownloader.figshare.com/files/30950821"},
    {"name": "Rider.zip", "size": 3898076191, "md5": "22ba524a5217f74e018dd0a5d75de4e4",
     "url": "https://ndownloader.figshare.com/files/30950914"},
]

GB = 1000 ** 3
MB = 1000 ** 2
CHUNK = 1024 * 1024
# Before downloading, we don't yet know how big the unzipped files will be; we assume up to this
# many times the zip size.  After downloading, the exact size is read from the zip itself.
UNZIP_GUESS = 1.5

LOG_FILE = None


class StopRun(Exception):
    """A problem that stops the run with a plain message (run again to continue)."""


def log(msg, end="\n"):
    print(msg, end=end, flush=True)
    if LOG_FILE and end == "\n" and msg.strip():
        try:
            with open(LOG_FILE, "a", encoding="utf-8") as f:
                f.write("%s  %s\n" % (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), msg.strip()))
        except OSError:
            pass


def gb(n):
    return "%.2f GB" % (n / GB)


def free_space(path):
    return shutil.disk_usage(path).free


# ---------------------------------------------------------------- network
_CTX = None


def _context(use_certifi=False):
    if use_certifi:
        import certifi  # only if the default certificates fail
        return ssl.create_default_context(cafile=certifi.where())
    return ssl.create_default_context()


def open_url(url, headers=None, timeout=60):
    """urlopen with certificate checking always on (never turned off)."""
    global _CTX
    h = {"User-Agent": USER_AGENT}
    if headers:
        h.update(headers)
    req = urllib.request.Request(url, headers=h)
    if not url.lower().startswith("https://"):
        return urllib.request.urlopen(req, timeout=timeout)
    if _CTX is None:
        _CTX = _context()
    try:
        return urllib.request.urlopen(req, timeout=timeout, context=_CTX)
    except urllib.error.URLError as e:
        if isinstance(getattr(e, "reason", None), ssl.SSLCertVerificationError):
            try:
                _CTX = _context(use_certifi=True)
            except ImportError:
                raise StopRun("The secure connection to figshare could not be checked (certificate problem). "
                              "If you are on a school/work network, try a home network.")
            return urllib.request.urlopen(req, timeout=timeout, context=_CTX)
        raise


def file_list(api_url, use_known=True):
    files = {f["name"]: dict(f) for f in KNOWN_FILES} if use_known else {}
    try:
        with open_url(api_url, timeout=30) as r:
            data = json.loads(r.read().decode("utf-8"))
        found = 0
        for f in data.get("files", []):
            name = f.get("name", "")
            if not name.lower().endswith(".zip") or f.get("is_link_only"):
                continue
            entry = files.setdefault(name, {"name": name})
            for key, src in (("size", "size"), ("md5", "computed_md5"), ("url", "download_url")):
                if f.get(src):
                    if entry.get(key) and entry[key] != f[src]:
                        log("  note: figshare now lists a different %s for %s - using figshare's" % (key, name))
                    entry[key] = f[src]
            found += 1
        log("Read figshare's file list (%d zip files)." % found)
    except StopRun:
        raise
    except Exception as e:  # noqa: BLE001 - any failure here just means: use the built-in list
        if not files:
            raise StopRun("Could not read figshare's file list (%s)." % e)
        log("Could not read figshare's file list (%s) - using the list built into this script." % e)
    out = [f for f in files.values() if f.get("size") and f.get("md5") and f.get("url")]
    return sorted(out, key=lambda f: f["size"])


# ---------------------------------------------------------------- download
def md5_of(path, label):
    h = hashlib.md5()
    total = os.path.getsize(path)
    done = 0
    last = 0.0
    with open(path, "rb") as f:
        while True:
            b = f.read(8 * CHUNK)
            if not b:
                break
            h.update(b)
            done += len(b)
            now = time.time()
            if now - last > 1.0:
                log("\r  checking %s ... %3d%%" % (label, 100 * done // max(total, 1)), end="")
                last = now
    log("\r  checking %s ... done   " % label)
    return h.hexdigest()


def download(entry, folder, tries, min_free):
    name, size, url = entry["name"], int(entry["size"]), entry["url"]
    final = os.path.join(folder, name)
    part = final + ".part"
    if os.path.exists(final) and os.path.getsize(final) == size:
        log("  %s is already downloaded." % name)
        return final

    for attempt in range(1, tries + 1):
        have = os.path.getsize(part) if os.path.exists(part) else 0
        if have > size:                       # our own leftover, larger than the real file: start again
            os.remove(part)
            have = 0
        if have == size:
            break
        need = (size - have) + int(UNZIP_GUESS * size) + min_free
        free = free_space(folder)
        if free < need:
            raise StopRun("Not enough free space on this drive for %s: %s free, about %s needed "
                          "(download + unzip + %s kept free). Free some space and run again."
                          % (name, gb(free), gb(need), gb(min_free)))
        headers = {"Range": "bytes=%d-" % have} if have else {}
        if have:
            log("  continuing %s from %s" % (name, gb(have)))
        else:
            log("  downloading %s (%s)" % (name, gb(size)))
        try:
            with open_url(url, headers=headers, timeout=60) as r:
                status = getattr(r, "status", 200)
                if have and status != 206:
                    log("  the server sent the whole file again - starting %s from the beginning" % name)
                    have = 0
                mode = "ab" if have else "wb"
                t0, last, got0 = time.time(), 0.0, have
                with open(part, mode) as f:
                    while True:
                        b = r.read(CHUNK)
                        if not b:
                            break
                        f.write(b)
                        have += len(b)
                        now = time.time()
                        if now - last > 1.0:
                            speed = (have - got0) / max(now - t0, 1e-6)
                            left = (size - have) / speed if speed > 0 else 0
                            log("\r  %s  %s / %s (%3d%%)  %5.1f MB/s  about %d min left   "
                                % (name, gb(have), gb(size), 100 * have // size, speed / MB, left // 60 + 1), end="")
                            last = now
                log("")
            if have < size:
                log("  the connection stopped at %s of %s (try %d of %d)" % (gb(have), gb(size), attempt, tries))
        except urllib.error.HTTPError as e:
            if e.code == 416 and have == size:
                break
            log("\n  the server answered %s (try %d of %d)" % (e.code, attempt, tries))
        except (urllib.error.URLError, http.client.HTTPException, socket.timeout, TimeoutError,
                ConnectionError, OSError) as e:
            log("\n  connection problem: %s (try %d of %d)" % (getattr(e, "reason", None) or type(e).__name__,
                                                             attempt, tries))
        have = os.path.getsize(part) if os.path.exists(part) else 0
        if have == size:
            break
        if attempt < tries:
            wait = min(60, 5 * attempt)
            log("  waiting %d s, then continuing ..." % wait)
            time.sleep(wait)

    have = os.path.getsize(part) if os.path.exists(part) else 0
    if have != size:
        raise StopRun("%s is not complete yet (%s of %s). Check the internet connection and run again - "
                      "it will continue where it stopped." % (name, gb(have), gb(size)))
    os.replace(part, final)
    return final


def verified_zip(entry, folder, tries, min_free):
    """Download, then check size + MD5. A bad file is removed and downloaded once more."""
    for round_ in (1, 2):
        path = download(entry, folder, tries, min_free)
        got = md5_of(path, entry["name"])
        if got == entry["md5"].lower():
            log("  %s matches figshare's checksum." % entry["name"])
            return path
        log("  %s does NOT match figshare's checksum (damaged download) - removing it." % entry["name"])
        os.remove(path)
        if round_ == 2:
            raise StopRun("%s was damaged twice in a row. Run the script again later." % entry["name"])
    return None


# ---------------------------------------------------------------- unzip
def _skip(name):
    base = name.rsplit("/", 1)[-1]
    return name.startswith("__MACOSX/") or base.startswith("._") or base in (".DS_Store", "Thumbs.db")


def unzip(zip_path, data_dir, group, min_free):
    root_real = os.path.realpath(data_dir)
    with zipfile.ZipFile(zip_path) as z:
        members = [m for m in z.infolist() if not _skip(m.filename)]
        tops = {m.filename.replace("\\", "/").split("/")[0] for m in members}
        one_top = len(tops) == 1 and all("/" in m.filename.replace("\\", "/") or m.is_dir() for m in members)
        base = data_dir if one_top else os.path.join(data_dir, group)
        base_real = os.path.realpath(base)
        todo = []
        for m in members:
            target = os.path.realpath(os.path.join(base, m.filename))
            if not (target == base_real or target.startswith(base_real + os.sep)) \
                    or not target.startswith(root_real + os.sep):
                raise StopRun("%s contains a file that would land outside the AVT folder (%s) - stopped "
                              "without unzipping." % (os.path.basename(zip_path), m.filename))
            if m.is_dir():
                continue
            if os.path.exists(target) and os.path.getsize(target) == m.file_size:
                continue                      # already unzipped on an earlier run
            todo.append((m, target))
        need = sum(m.file_size for m, _ in todo) + min_free
        free = free_space(data_dir)
        if free < need:
            raise StopRun("Not enough free space to unzip %s: %s free, %s needed (incl. %s kept free). "
                          "The zip is kept; free some space and run again."
                          % (os.path.basename(zip_path), gb(free), gb(need), gb(min_free)))
        log("  unzipping %s: %d files, %s" % (os.path.basename(zip_path), len(todo),
                                              gb(sum(m.file_size for m, _ in todo))))
        for i, (m, target) in enumerate(todo, 1):
            os.makedirs(os.path.dirname(target), exist_ok=True)
            tmp = target + ".unzipping"
            with z.open(m) as src, open(tmp, "wb") as dst:   # zipfile checks each file's CRC while reading
                shutil.copyfileobj(src, dst, CHUNK)
            if os.path.getsize(tmp) != m.file_size:
                raise StopRun("Unzipped %s has the wrong size - run again." % m.filename)
            os.replace(tmp, target)
            if i % 5 == 0 or i == len(todo):
                log("\r  unzipped %d / %d files   " % (i, len(todo)), end="")
        log("")
        files = [m for m in members if not m.is_dir()]
        return base, len(files), sum(m.file_size for m in files)


# ---------------------------------------------------------------- main
ABOUT = """AVT - Aortic Vessel Tree CTA datasets and segmentations
=========================================================
Downloaded by download_avt.py on {date} from figshare: {page}

56 real CT angiography scans (Dongyang 18, KiTS 20, Rider 18) with masks of the aorta and its
branches (aortic vessel tree).  Mostly healthy aortas; the collection includes one abdominal
aortic aneurysm and five aortic dissections.  The masks were made semi-automatically.

Please cite if you use it in your work:
  L. Radl et al. "Aortic Vessel Tree (AVT) CTA Datasets and Segmentations". Figshare, 2021.
  L. Radl, Y. Jin, A. Pepe, J. Li, C. Gsaxner, F. Zhao, J. Egger. "AVT: Multicenter Aortic Vessel
  Tree CTA Dataset Collection with Ground Truth Segmentation Masks". Data in Brief 40, 107801 (2022).

Licence: the figshare record names none; it says the collection partly builds on other public
collections (KiTS19, RIDER Lung CT) and that their licences apply.  Fine for testing your own
software; check those licences before publishing or selling anything made from it.

Note: the KiTS and Rider scans store CT values with a +1024 offset compared with Dongyang
(published by the SEG.A. 2023 challenge teams) - the comparison script will handle that.
"""


def main():
    global LOG_FILE
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description="Download and unzip the AVT CTA dataset from figshare.")
    ap.add_argument("--only", choices=["Dongyang", "KiTS", "Rider"], action="append",
                    help="download only this group (can be given more than once)")
    ap.add_argument("--keep-zips", action="store_true", help="keep the zip files after unzipping")
    ap.add_argument("--dest", default=os.path.join(here, "AVT"), help="folder for the data (default: AVT next to this script)")
    ap.add_argument("--min-free-gb", type=float, default=10.0, help="always leave at least this much free space (default 10)")
    ap.add_argument("--tries", type=int, default=8, help=argparse.SUPPRESS)
    ap.add_argument("--api-url", default=API_URL, help=argparse.SUPPRESS)
    ap.add_argument("--no-builtin-list", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()

    data_dir = os.path.abspath(args.dest)
    os.makedirs(data_dir, exist_ok=True)
    LOG_FILE = os.path.join(data_dir, "download_log.txt")
    min_free = int(args.min_free_gb * GB)

    log("=" * 70)
    log("AVT dataset download  ->  %s" % data_dir)
    log("Free space on this drive: %s (keeping at least %s free)" % (gb(free_space(data_dir)), gb(min_free)))
    with open(os.path.join(data_dir, "ABOUT_THIS_DATA.txt"), "w", encoding="utf-8", newline="\r\n") as f:
        f.write(ABOUT.format(date=datetime.now().strftime("%Y-%m-%d"), page=PAGE_URL))

    files = file_list(args.api_url, use_known=not args.no_builtin_list)
    if args.only:
        wanted = {o.lower() + ".zip" for o in args.only}
        files = [f for f in files if f["name"].lower() in wanted]
    if not files:
        raise StopRun("Nothing to download.")
    log("To do (smallest first): " + ", ".join("%s (%s)" % (f["name"], gb(f["size"])) for f in files))

    done = []
    for entry in files:
        group = entry["name"][:-4]
        marker = os.path.join(data_dir, ".%s_unzipped_ok.txt" % group)
        log("-" * 70)
        log("%s" % group)
        if os.path.exists(marker):
            log("  already downloaded, checked and unzipped - skipping.")
            done.append(group)
            continue
        zip_path = verified_zip(entry, data_dir, args.tries, min_free)
        base, n_files, n_bytes = unzip(zip_path, data_dir, group, min_free)
        with open(marker, "w", encoding="utf-8") as f:
            f.write("%s unzipped %s: %d files, %d bytes, zip md5 %s, into %s\n"
                    % (entry["name"], datetime.now().isoformat(timespec="seconds"), n_files, n_bytes,
                       entry["md5"], base))
        log("  %s ready: %d files (%s) in %s" % (group, n_files, gb(n_bytes), base))
        if not args.keep_zips:
            os.remove(zip_path)
            log("  deleted %s (kept the unzipped files)" % entry["name"])
        done.append(group)

    log("=" * 70)
    total = 0
    for dp, _, fns in os.walk(data_dir):
        for fn in fns:
            total += os.path.getsize(os.path.join(dp, fn))
    log("FINISHED: %s" % ", ".join(done))
    log("AVT folder now holds %s; free space left on this drive: %s" % (gb(total), gb(free_space(data_dir))))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except StopRun as e:
        log("")
        log("STOPPED: %s" % e)
        sys.exit(1)
    except KeyboardInterrupt:
        log("")
        log("STOPPED by you. Run the script again to continue where it stopped.")
        sys.exit(1)
