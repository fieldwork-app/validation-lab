#!/usr/bin/env python3
"""Fetch only the AR6 confidence-output members this project needs, by HTTP range.

The archives are 9.24 GB and 8.75 GB; the members needed total about 1.8 GB: medium confidence for the five
scenarios (440 MB for SSP1-2.6, 2-4.5 and 5-8.5, fetched 2026-10-09; SSP1-1.9 and 3-7.0 added 2026-12-15), and low
confidence for the three AR6 gives it for (1.05 GB, added 2026-12-15), which carries the ice-sheet processes medium
confidence leaves out. Each member is deflated, so it is fetched whole, never in part. Zenodo honours
Range on its API URLs, so the central directory is read from the tail and only the wanted
members are pulled. Nothing large is ever stored.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from remote_zip import open_remote_zip, extract_member_fast

BASE = 'https://zenodo.org/api/records/6382554/files/{}/content'
ARCHIVES = {
    'vlm':   ('ar6-regional-confidence.zip',        'ar6-regional-confidence/regional'),
    'novlm': ('ar6-regional_novlm-confidence.zip',  'ar6-regional_novlm-confidence/regional_novlm'),
}
# (confidence, scenario, cache name): medium as it was named, low with its confidence in the name.
WANTED = [('medium', s, '{}_' + s + '.nc') for s in ('ssp119', 'ssp126', 'ssp245', 'ssp370', 'ssp585')] + \
         [('low', s, '{}_low_' + s + '.nc') for s in ('ssp126', 'ssp245', 'ssp585')]
CACHE = pathlib.Path(__file__).parent.parent / '.cache' / 'ar6'

def member(root, confidence, scenario):
    return f'{root}/confidence_output_files/{confidence}_confidence/{scenario}/total_{scenario}_{confidence}_confidence_values.nc'

def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    for family, (archive, root) in ARCHIVES.items():
        url = BASE.format(archive)
        zf = None
        for confidence, scenario, named in WANTED:
            out = CACHE / named.format(family)
            if out.exists() and out.stat().st_size > 0:
                print(f'have    {out.name} ({out.stat().st_size/1e6:.1f} MB)', flush=True)
                continue
            zf = zf or open_remote_zip(url)
            name = member(root, confidence, scenario)
            print(f'fetch   {out.name} from {archive}', flush=True)
            size = extract_member_fast(url, name, out, zinfo=zf.getinfo(name))
            print(f'wrote   {out.name} ({size/1e6:.1f} MB)', flush=True)

if __name__ == '__main__':
    main()
