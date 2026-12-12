"""Bundle paired Warp and native delay trials; keep raw inputs so counts can be audited."""
import argparse
import gzip
import json
from pathlib import Path
from statistics import mean


def summary(group):
    return dict(n=len(group), clear=sum(int(r['clear']) for r in group),
                falls=sum(int(r['falls']) for r in group),
                rmse=round(mean(r['rmse'] for r in group), 5),
                horizon_mae_ms=round(mean(r['estimate_mae_ms'] for r in group), 3))


def summarize(rows):
    result = {'all': summary(rows)}
    for field in ['profile', 'case']:
        result[field] = {k: summary([r for r in rows if r[field] == k]) for k in sorted({r[field] for r in rows})}
    return result


def terrain(h, w):
    if not h:
        return 'flat'
    if w < 20:
        return 'gap' if h < 0 else 'threshold'
    return 'stairs_up' if h > 0 else 'stairs_down'


def warp(data):
    out = {}
    profiles = data['records'][0]['domains']
    for j, name in enumerate(data['modes']):
        rows = []
        for i, profile in enumerate(profiles):
            for k, hw in enumerate(data['lanes']):
                values = {key: v[j][i][k] for key, v in data['raw'].items()}
                rows.append(dict(profile=profile, case=terrain(*hw), **values))
        out[str(name)] = summarize(rows)
    return out


def native(data):
    out = {}
    reference = None
    for mode, cases in data.items():
        signatures = [(c['profile'], c['case'], c['domain'], c['lag_ticks']) for c in cases]
        if reference is not None and signatures != reference:
            raise ValueError('CPU conditions differ between variants')
        reference = signatures
        rows = []
        for c in cases:
            error = mean(abs(a-b)*20 for a, b in zip(c['lag_ticks'], c['estimate_ticks'], strict=True))
            rows.append(dict(case=c['case'], profile=c['profile'], clear=c['clear_and_survive'],
                             falls=c['falls'], rmse=c['tracking_rmse'], estimate_mae_ms=error))
        out[mode] = summarize(rows)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('inputs', type=Path)
    p.add_argument('out', type=Path)
    a = p.parse_args()

    def get(name):
        return json.loads((a.inputs/f'{name}.json').read_text())

    raw = {'timing_warp': get('timing-warp'), 'timing_native': get('timing-native')}
    for key in ['stairs', 'mixed', 'attack']:
        raw['warp_'+key] = get('hold-'+key)
        if key != 'attack':
            base = get(f'hold-{key}-v1')
            raw['native_'+key] = dict(none=base['0'], ewma=base['-1'],
                                     learned=get(f'hold-{key}-v2')['-2'], strength=get(f'hold-{key}-v3')['-2'])
    results = dict(hardware_ready=False, deployment_allowed=False)
    for key, values in raw.items():
        report = results[key] = (warp if 'warp' in key else native)(values)
        print(key, {mode: (v['all']['clear'], v['all']['falls'], v['all']['n']) for mode, v in report.items()})
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out/'results.json').write_text(json.dumps(results, indent=2)+'\n')
    content = json.dumps(raw, allow_nan=False, separators=(',', ':')).encode()
    (a.out/'trials.json.gz').write_bytes(gzip.compress(content, mtime=0))


if __name__ == '__main__':
    main()
