"""Download selected country subsets of RDD2022 without fetching the full 13 GB archive.

RDD2022 (Arya et al., CRDDC 2022, CC BY 4.0) is published on figshare as one
ZIP file that itself contains one *stored* (uncompressed) ZIP per country.
Because ZIP keeps its index at the end of the file, we can read the index with
HTTP range requests and then stream only the bytes of the inner country ZIPs
we need, and finally extract them into ``data/raw/RDD2022/<Country>/``.

Usage:
    python ml/download_dataset.py                       # countries from config
    python ml/download_dataset.py --countries Czech     # override
    python ml/download_dataset.py --from-zip /path/RDD2022_released_through_CRDDC2022.zip
"""
from __future__ import annotations

import argparse
import logging
import shutil
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from roaddamage.config import load_config, resolve_path  # noqa: E402

log = logging.getLogger("download")
CHUNK = 4 * 1024 * 1024


def _copy_member(src_zip: zipfile.ZipFile, name: str, dest: Path, size: int) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    done = 0
    with src_zip.open(name) as src, open(tmp, "wb") as out:
        while True:
            buf = src.read(CHUNK)
            if not buf:
                break
            out.write(buf)
            done += len(buf)
            print(f"\r  {name}: {done / 1e6:7.1f} / {size / 1e6:.1f} MB", end="", flush=True)
    print()
    tmp.rename(dest)


def fetch_country_zips(countries: list[str], url: str | None, local_zip: Path | None, raw_dir: Path) -> list[Path]:
    """Return local paths of the per-country zips, downloading them if needed."""
    zips_dir = raw_dir / "zips"
    zips_dir.mkdir(parents=True, exist_ok=True)

    if local_zip is not None:
        outer = zipfile.ZipFile(local_zip)
    else:
        try:
            from remotezip import RemoteZip
        except ImportError as exc:  # pragma: no cover
            raise SystemExit("pip install remotezip  (needed for partial download)") from exc
        log.info("Reading remote archive index: %s", url)
        outer = RemoteZip(url)

    members = {Path(i.filename).stem: i for i in outer.infolist() if i.filename.endswith(".zip")}
    log.info("Countries available in archive: %s", ", ".join(sorted(members)))
    paths = []
    with outer:
        for country in countries:
            if country not in members:
                raise SystemExit(f"Country '{country}' not found. Available: {sorted(members)}")
            info = members[country]
            dest = zips_dir / f"{country}.zip"
            if dest.exists() and dest.stat().st_size == info.file_size:
                log.info("%s already downloaded (%s)", country, dest)
            else:
                log.info("Fetching %s (%.1f MB)", country, info.file_size / 1e6)
                _copy_member(outer, info.filename, dest, info.file_size)
            paths.append(dest)
    return paths


def extract(country_zip: Path, raw_dir: Path) -> Path:
    target = raw_dir / "RDD2022"
    country = country_zip.stem
    if (target / country / "train" / "annotations").exists():
        log.info("%s already extracted", country)
        return target / country
    log.info("Extracting %s ...", country_zip.name)
    with zipfile.ZipFile(country_zip) as z:
        z.extractall(target)
    # Some archives nest an extra folder level; normalise to RDD2022/<Country>/train
    found = next(target.rglob(f"{country}/train"), None)
    if found and found.parent != target / country:
        shutil.move(str(found.parent), str(target / country))
    return target / country


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = load_config()["dataset"]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--countries", nargs="+", default=cfg["countries"])
    ap.add_argument("--url", default=cfg["source_url"])
    ap.add_argument("--from-zip", type=Path, help="Use a locally downloaded full RDD2022 archive instead")
    ap.add_argument("--keep-zips", action="store_true", help="Keep per-country zips after extraction")
    args = ap.parse_args()

    raw_dir = resolve_path(load_config()["paths"]["raw_data"])
    zips = fetch_country_zips(args.countries, args.url, args.from_zip, raw_dir)
    for z in zips:
        out = extract(z, raw_dir)
        n_xml = len(list((out / "train" / "annotations" / "xmls").glob("*.xml")))
        log.info("%s: %d annotation files", out.name, n_xml)
        if not args.keep_zips:
            z.unlink()
    log.info("Done. Next: python ml/prepare_dataset.py")


if __name__ == "__main__":
    main()
