import collections
import hashlib
import json
import pathlib
import tarfile

root = pathlib.Path('/mnt/oss/users/zyh/experiments/robotwin2-mechanism-v1/full-20261109T030009-3ddceb')
by_mode = {}
rows = {}
archives = []
for lane in ('lane-00', 'lane-01'):
    path = root / lane / 'results.tar.gz'
    count = 0
    with tarfile.open(path, 'r|gz') as stream:
        for member in stream:
            if not member.isfile() or not member.name.endswith('/result.json'):
                continue
            record = json.load(stream.extractfile(member))
            if not isinstance(record, dict) or 'mode' not in record or 'events' not in record:
                continue
            mode = record['mode']
            stats = by_mode.setdefault(mode, {'episodes': 0, 'gate_events': 0,
                'gate_replan': collections.Counter(), 'nonempty_gate_replan': collections.Counter(),
                'chosen_interval': collections.Counter(), 'used_solver_steps': collections.Counter(),
                'probability_range': {}, 'input_hashes': set(), 'prediction_steps': 0})
            stats['episodes'] += 1
            stats['used_solver_steps'].update(map(str, record['solver_steps_per_call']))
            predictions = []
            for event in record['events']:
                if 'new_prediction' in event:
                    predictions.append([event['step'], event['new_prediction']])
                answer = event.get('answer')
                if not answer:
                    continue
                stats['gate_events'] += 1
                choice = str(event.get('gate_replan'))
                stats['gate_replan'][choice] += 1
                if not event.get('queue_empty'):
                    stats['nonempty_gate_replan'][choice] += 1
                stats['chosen_interval'][str(event.get('chosen_interval'))] += 1
                stats['input_hashes'].add(answer['input_sha256'])
                for slot, options in answer['distributions'].items():
                    for option, value in options.items():
                        key = slot + ':' + option
                        limits = stats['probability_range'].setdefault(key, [value, value])
                        limits[0] = min(limits[0], value)
                        limits[1] = max(limits[1], value)
            stats['prediction_steps'] += len(predictions)
            key = (record['id'], mode)
            if key in rows:
                raise ValueError('duplicate scene/mode')
            rows[key] = hashlib.sha256(json.dumps(predictions, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
            count += 1
    archives.append({'lane': lane, 'bytes': path.stat().st_size, 'rows': count})
    print(json.dumps({'progress': lane, 'rows': count}), flush=True)

pairs = [('pi05-native', 'jev-check40-k10'), ('pi05-native', 'jev-check10-k10'),
         ('pi05-native', 'jev-adaptive-check-k10'), ('replan40-k5', 'jev-budget-check40')]
comparisons = []
for reference, variant in pairs:
    cases = [case for case, mode in rows if mode == reference]
    mismatches = [case for case in cases if rows.get((case, variant)) != rows[case, reference]]
    comparisons.append({'reference': reference, 'variant': variant, 'n': len(cases),
                        'identical_prediction_schedules_and_arrays': len(cases) - len(mismatches),
                        'mismatches': mismatches})
for stats in by_mode.values():
    stats['unique_input_hashes'] = len(stats.pop('input_hashes'))
print(json.dumps({'archives': archives, 'rows': len(rows), 'by_mode': by_mode,
                  'prediction_comparisons': comparisons}, ensure_ascii=False), flush=True)
