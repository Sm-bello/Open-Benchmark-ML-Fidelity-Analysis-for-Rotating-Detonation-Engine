"""E10: read archived startup diagnostics, never launch a solver.

python reacting_check.py /path/to/cases/verification
Requires metadata.csv and one ROLE-*/history.csv per role. Reports only
summary values; no case identifiers, paths or raw histories on success.
"""
import argparse
import csv
import json
import math
from pathlib import Path


FRAMES = {'off': 2, 'on': 2, 'startup': 30, 'half_dt': 30}
SIGNALS = ('H2O_max', 'H2O_mean', 'Qdot_max_W_m3', 'power_W')
FIELDS = ('time_s', 'p_min_Pa', 'p_max_Pa', 'T_min_K', 'T_max_K', *SIGNALS, 'closure_max')
CONDITION = ('phi', 'p0', 'T0')
CLOSURE_LIMIT = 0.001


def read_rows(path, fields):
    with path.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f, strict=True)
        header = reader.fieldnames or []
        if len(set(header)) != len(header) or not set(fields).issubset(header):
            raise ValueError(f'{path.name}: missing or duplicate columns')
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f'{path.name}: malformed row {reader.line_num}')
            for key in fields:
                if key != 'case':
                    row[key] = float(row[key])
                    if not math.isfinite(row[key]):
                        raise ValueError(f'{path.name}: nonfinite {key}')
            yield row


def history(folder, role):
    rows = list(read_rows(folder / 'history.csv', FIELDS))
    if len(rows) != FRAMES[role]:
        raise ValueError(f'{role}: expected {FRAMES[role]} frames')
    for i, r in enumerate(rows, 1):
        if not math.isclose(r['time_s'], i / 1e6, rel_tol=0, abs_tol=1e-15):
            raise ValueError(f'{role}: expected sample at {i} us')
        if not (0 < r['p_min_Pa'] <= r['p_max_Pa'] and 0 < r['T_min_K'] <= r['T_max_K']):
            raise ValueError(f'{role}: invalid pressure or temperature at {i} us')
        if not 0 <= r['closure_max'] <= CLOSURE_LIMIT:
            raise ValueError(f'{role}: species closure failure at {i} us')
        if not 0 <= r['H2O_mean'] <= r['H2O_max'] <= 1:
            raise ValueError(f'{role}: invalid water fractions at {i} us')
        if role == 'off' and any(r[k] != 0 for k in SIGNALS):
            raise ValueError('off: unexpected water or heat release')
    if role != 'off' and (rows[-1]['H2O_max'] <= 1e-6 or not any(
            r['Qdot_max_W_m3'] > 0 and r['power_W'] > 0 for r in rows)):
        raise ValueError(f'{role}: product or heat release not demonstrated')
    return rows


def sensitivity(base, fine, field):
    # Differences of spatial maxima at matching times, not field errors.
    delta = [abs(a[field] - b[field]) for a, b in zip(base, fine)]
    percent = [100 * (d / b[field]) for d, b in zip(delta, fine)]
    return {'final_absolute_difference': delta[-1], 'final_percent': percent[-1],
            'largest_percent': max(percent), 'largest_percent_at_us': percent.index(max(percent)) + 1,
            'maxima_series_rmse': math.hypot(*delta) / math.sqrt(len(delta))}


def diagnose(root):
    root = Path(root)
    folders = {}
    for role in FRAMES:
        matches = [p for p in root.glob(role + '-*') if p.is_dir()]
        if len(matches) != 1:
            raise ValueError(f'expected one {role} directory, found {len(matches)}')
        folders[role] = matches[0]
    meta = {}
    for row in read_rows(root / 'metadata.csv', ('case', *CONDITION)):
        values = tuple(row[k] for k in CONDITION)
        if row['case'] in meta or min(values) <= 0:
            raise ValueError('duplicate case or invalid operating condition')
        meta[row['case']] = values
    if set(meta) != {folders[k].name for k in ('startup', 'half_dt')}:
        raise ValueError('metadata must identify exactly the two long histories')
    if len(set(meta.values())) != 1:
        raise ValueError('different operating conditions confound time-step sensitivity')
    runs = {role: history(folder, role) for role, folder in folders.items()}
    summaries = {}
    for role, rows in runs.items():
        summaries[role] = {
            'frames': len(rows), 'worst_closure': max(r['closure_max'] for r in rows),
            'final': {k: rows[-1][k] for k in ('p_max_Pa', 'T_max_K', *SIGNALS)}}
    return {
        'scope': 'E10 archived startup diagnostics only; not physical validation or convergence evidence',
        'reaction_control': 'pass', 'species_closure_limit': CLOSURE_LIMIT,
        'runs': summaries, 'condition': dict(zip(CONDITION, next(iter(meta.values())))),
        'distinct_operating_conditions': len(set(meta.values())),
        'independent_condition_holdout_possible': False,
        'reason': 'One condition; time-step variants, short controls and saved frames are not independent conditions.',
        'comparison': '30 matched spatial maxima, 1-30 us; percent = 100 * abs(startup - half_dt) / half_dt',
        'sensitivity': {k: sensitivity(runs['startup'], runs['half_dt'], k)
                        for k in ('p_max_Pa', 'T_max_K')}}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path, help='verification archive directory')
    args = parser.parse_args(argv)
    try:
        print(json.dumps(diagnose(args.archive), indent=2, allow_nan=False))
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
