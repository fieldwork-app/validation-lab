#!/usr/bin/env python3
"""Checks of the AR6 extract by decade (content/results/ar6-philippines-gauges-by-decade.csv), against itself and
against the 2050 and 2100 extract it was made beside. Reads only the two CSVs; no NetCDF needed.

python3 scripts/check_ar6_by_decade.py
"""
import csv, pathlib, sys
R = pathlib.Path(__file__).parent.parent / 'content' / 'results'
decade = list(csv.DictReader((R / 'ar6-philippines-gauges-by-decade.csv').open()))
old = list(csv.DictReader((R / 'ar6-philippines-gauges-extract.csv').open()))
failed = []
def check(ok, what):
    print(('ok    ' if ok else 'FAIL  ') + what)
    if not ok: failed.append(what)

sites = {r['site_id'] for r in decade}
files = {(r['basis'], r['scenario']) for r in decade}
check(len(sites) == 8, f'8 gauges ({len(sites)})')
check(files == {('medium', s) for s in ('ssp119', 'ssp126', 'ssp245', 'ssp370', 'ssp585')}
      | {('low', s) for s in ('ssp126', 'ssp245', 'ssp585')}, 'five scenarios at medium confidence, three at low')
check({int(r['year']) for r in decade} == set(range(2020, 2151, 10)), 'every decade 2020 to 2150')
check({r['quantile'] for r in decade} == {'0.17', '0.5', '0.83'}, 'the median and the likely range only')
check(len(decade) == 8 * 8 * 2 * 14 * 3, f'one row per gauge, file, family, decade and quantile ({len(decade)})')
check(all(r['value_mm'] != '' for r in decade), 'no value missing')

# Each point's low, middle and high in order.
point = {}
for r in decade:
    point.setdefault((r['site_id'], r['basis'], r['scenario'], r['family'], r['year']), {})[r['quantile']] = float(r['value_mm'])
bad = [k for k, q in point.items() if not q['0.17'] <= q['0.5'] <= q['0.83']]
check(not bad, f'17th <= median <= 83rd at every point ({len(bad)} out of order)')

# The same values as the 2050 and 2100 extract where both have them.
key = lambda r: (r['site_id'], r['scenario'], r['family'], r['year'], r['quantile'])
medium = {key(r): r['value_mm'] for r in decade if r['basis'] == 'medium'}
old_values = {key(r): r['value_mm'] for r in old}
differ = [k for k, v in old_values.items() if medium.get(k) != v]
check(not differ and len(old) == 288, f'the 2050 and 2100 extract\'s {len(old)} values, the same here ({len(differ)} differ)')

# The likely range widens with time in every series: a projection's uncertainty grows.
narrows = [k for k in {k[:4] for k in point}
           if (point[k + ('2150',)]['0.83'] - point[k + ('2150',)]['0.17']) < (point[k + ('2050',)]['0.83'] - point[k + ('2050',)]['0.17'])]
check(not narrows, f'the likely range is wider in 2150 than in 2050 in every series ({len(narrows)} narrower)')
sys.exit(1 if failed else 0)
