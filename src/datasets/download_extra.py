"""
src/datasets/download_extra.py
==============================
Downloads and extracts the two additional public HAR benchmark datasets used in
Manuel Gil-Martín's thesis (PAMAP2 and USC-HAD) into `data/pamap2` and `data/usc_had`.
"""

import os
import zipfile
import requests

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.path.join(ROOT, "data")


def download_file(url, dest):
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    if os.path.exists(dest) and os.path.getsize(dest) > 1_000_000:
        print(f"[SKIP] Already downloaded: {dest}")
        return
    print(f"[DOWNLOAD] {url} -> {dest}")
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        done = 0
        with open(dest, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
                    done += len(chunk)
                    if total > 0 and done % (50 * 1024 * 1024) < 1024 * 1024:
                        print(f"  {done / 1e6:.1f} / {total / 1e6:.1f} MB ({100*done/total:.1f}%)", flush=True)
    print(f"[OK] Downloaded {dest} ({os.path.getsize(dest)/1e6:.1f} MB)")


def download_pamap2():
    out_dir = os.path.join(DATA_DIR, "pamap2")
    if os.path.exists(os.path.join(out_dir, "PAMAP2_Dataset", "Protocol", "subject101.dat")):
        print("[SKIP] PAMAP2 already extracted.")
        return
    zip_path = os.path.join(out_dir, "pamap2_uci_bundle.zip")
    urls = [
        "https://archive.ics.uci.edu/static/public/231/pamap2+physical+activity+monitoring.zip",
        "https://archive.ics.uci.edu/ml/machine-learning-databases/00231/PAMAP2_Dataset.zip",
    ]
    for u in urls:
        try:
            download_file(u, zip_path)
            break
        except Exception as e:
            print(f"  Mirror failed ({u}): {e}")
    print(f"[EXTRACT] {zip_path} -> {out_dir}")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(out_dir)
    # Handle nested PAMAP2_Dataset.zip if UCI wraps it
    for root, _, files in os.walk(out_dir):
        for fn in files:
            p = os.path.join(root, fn)
            if fn == "PAMAP2_Dataset.zip" and p != zip_path and os.path.getsize(p) > 1_000_000:
                print(f"[EXTRACT NESTED] {p} -> {out_dir}")
                with zipfile.ZipFile(p, "r") as zf:
                    zf.extractall(out_dir)
    print("[OK] PAMAP2 ready.")


def download_uschad():
    out_dir = os.path.join(DATA_DIR, "usc_had")
    if os.path.exists(os.path.join(out_dir, "USC-HAD", "Subject1", "a1t1.mat")):
        print("[SKIP] USC-HAD already extracted.")
        return
    zip_path = os.path.join(out_dir, "USC-HAD.zip")
    urls = [
        "https://sipi.usc.edu/had/USC-HAD.zip",
    ]
    for u in urls:
        try:
            download_file(u, zip_path)
            break
        except Exception as e:
            print(f"  Mirror failed ({u}): {e}")
    print(f"[EXTRACT] {zip_path} -> {out_dir}")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(out_dir)
    print("[OK] USC-HAD ready.")


if __name__ == "__main__":
    download_uschad()
    download_pamap2()
