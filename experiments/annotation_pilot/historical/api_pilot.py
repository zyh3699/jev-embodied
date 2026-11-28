"""Small OpenLux labeling pilot. Credential is read from stdin, never persisted."""
import argparse
import base64
import datetime
import hashlib
import json
import math
import pathlib
import sys
import time
import urllib.error
import urllib.request

BASE = 'https://api.openlux.ai'
MODEL = 'gpt-6.1-sol'
PERSONAL = pathlib.Path('/mnt/oss/users/zyh')


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def utcnow():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def request_json(path, key=None, payload=None):
    headers = {'Accept': 'application/json', 'User-Agent': 'jev-label-pilot/1'}
    if key:
        headers['Authorization'] = 'Bearer ' + key
    data = None
    if payload is not None:
        headers['Content-Type'] = 'application/json'
        data = json.dumps(payload, ensure_ascii=False).encode()
    req = urllib.request.Request(BASE + path, data=data, headers=headers)
    opener = urllib.request.build_opener(NoRedirect())
    start = time.monotonic()
    try:
        with opener.open(req, timeout=55) as response:
            raw = response.read(8_000_000)
            result = json.loads(raw)
            return result, {'http_status': response.status,
                            'seconds': round(time.monotonic() - start, 3)}
    except urllib.error.HTTPError as error:
        # Never persist or print raw error bodies or authentication headers.
        return None, {'http_status': error.code,
                      'seconds': round(time.monotonic() - start, 3)}
    except Exception as error:
        return None, {'error_type': type(error).__name__,
                      'seconds': round(time.monotonic() - start, 3)}


def token_usage(key):
    value, meta = request_json('/api/usage/token/', key)
    if not value or meta.get('http_status') != 200:
        raise RuntimeError('Token usage query failed: ' + json.dumps(meta))
    data = value.get('data', {})
    used = data.get('total_used')
    if type(used) not in (int, float) or not math.isfinite(used) or used < 0:
        raise RuntimeError('Unrecognized usage accounting schema')
    return {'time': utcnow(), 'total_used': used,
            'unlimited_quota': data.get('unlimited_quota'),
            'numeric_usage_fields': {k: v for k, v in data.items()
                                     if k in ('total_granted', 'total_available')
                                     and isinstance(v, (int, float))}}


def billing(key):
    status, meta = request_json('/api/status')
    if not status or meta.get('http_status') != 200:
        raise RuntimeError('Public billing configuration unavailable')
    data = status.get('data', {})
    config = {k: data.get(k) for k in ('quota_per_unit', 'currency_type',
                                     'usd_exchange_rate', 'price', 'original_price')}
    if config['currency_type'] != 'USD' or not isinstance(config['quota_per_unit'], (int, float)):
        raise RuntimeError('Unexpected platform currency or quota unit')
    if not config['quota_per_unit'] > 0 or not isinstance(config['usd_exchange_rate'], (int, float)):
        raise RuntimeError('Invalid quota conversion')
    if not all(math.isfinite(config[k]) and config[k] > 0 for k in ('quota_per_unit', 'usd_exchange_rate')):
        raise RuntimeError('Invalid finite positive billing conversion')
    usage = token_usage(key)
    return {'time': utcnow(), 'public_status': config, 'token_usage': usage,
            'unit_note': 'Token quota units must be verified against provider documentation; USD values are platform credit deductions, not historical cash purchase cost.'}


PROMPT = """You annotate a robot execution checkpoint for training an external JEV decision selector.
Use only the provided past/reference and current images plus measured robot/action evidence.
The reference image is from the last VLA action prediction, NOT necessarily the last JEV check.
The image panels show head camera, left wrist, right wrist. Visual evidence comes from a compressed rollout video.
Robot state/action coordinates are dual-arm joint/gripper values, not object positions in world XYZ.
Give grounded, concise Chinese evidence. Never invent contact, force, object pose, motion or final success.
These are provisional recommendations, not counterfactually validated optimal labels.
Choose replan (request a new VLA prediction) only when evidence justifies changing the old queue; do not always replan merely because a checkpoint exists.
An empty queue requires replan. Otherwise continue/replan/unknown are allowed.
Next-check interval selects when JEV should next observe, NOT the VLA action horizon.
Solver budget selects the next VLA's flow iterations, NOT physical robot steps; both budgets predict 50 actions.
Do not infer that 10 solver iterations improve quality from task difficulty alone. When evidence cannot support a budget preference, output unknown.
For any unsupported decision output unknown instead of guessing. The available numeric options are inherited from this pilot interface, not claims of optimal values.
Return one JSON object, no markdown. Exactly these fields:
{
  "observation": "short description based on visible evidence",
  "visual_evidence": ["one or two concrete visible facts; distinguish the two images"],
  "event_type": "normal|contact_phase|possible_deviation|possible_stall|unclear",
  "replan": "continue|replan|unknown",
  "replan_reason": "short grounded reason",
  "next_check": "check_10|check_40|unknown",
  "next_check_reason": "short reason",
  "solver_budget": "steps_5|steps_10|unknown",
  "solver_reason": "short reason",
  "evidence": "sufficient|uncertain"
}
"""


def parse_label(text):
    if not isinstance(text, str):
        raise ValueError('missing text')
    clean = text.strip()
    if clean.startswith('```'):
        clean = clean.split('\n', 1)[1].rsplit('```', 1)[0].strip()
    value = json.loads(clean)
    choices = {'event_type': ['normal', 'contact_phase', 'possible_deviation', 'possible_stall', 'unclear'],
               'replan': ['continue', 'replan', 'unknown'],
               'next_check': ['check_10', 'check_40', 'unknown'],
               'solver_budget': ['steps_5', 'steps_10', 'unknown'],
               'evidence': ['sufficient', 'uncertain']}
    for field, allowed in choices.items():
        if value.get(field) not in allowed:
            raise ValueError('invalid ' + field)
    for field in ('observation', 'replan_reason', 'next_check_reason', 'solver_reason'):
        if not isinstance(value.get(field), str):
            raise ValueError('missing ' + field)
    if not isinstance(value.get('visual_evidence'), list) or not value['visual_evidence']:
        raise ValueError('missing visual evidence')
    return value


def messages(sample):
    content = [{'type': 'text', 'text': 'Measured evidence at the checkpoint:\n' +
                json.dumps(sample['state'], ensure_ascii=False, separators=(',', ':'))}]
    for frame in sample['images']:
        content += [{'type': 'text', 'text': frame['role'] + ', control_step=' + str(frame['control_step'])},
                    {'type': 'image_url', 'image_url': {'url': 'data:image/jpeg;base64,' + frame['jpeg_base64'],
                                                      'detail': 'low'}}]
    return [{'role': 'system', 'content': PROMPT}, {'role': 'user', 'content': content}]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['billing', 'run'])
    parser.add_argument('--out', type=pathlib.Path, required=True)
    parser.add_argument('--limit', type=int, default=1)
    parser.add_argument('--budget-cny', type=float, default=20.)
    args = parser.parse_args()
    out = args.out.resolve()
    if PERSONAL not in out.parents:
        raise RuntimeError('Output must be inside the authorized personal directory')
    if not 1 <= args.limit <= 40:
        raise RuntimeError('Pilot is limited to 40 distinct states')
    if not math.isfinite(args.budget_cny) or not 0 < args.budget_cny <= 20:
        raise RuntimeError('Budget must be positive and no more than 20 CNY')
    print('READY_FOR_SECRET_STDIN', flush=True)
    key = sys.stdin.readline().strip()
    if not key:
        raise RuntimeError('Missing secret')
    snapshot = billing(key)
    print(json.dumps({'billing_probe': snapshot}, ensure_ascii=False), flush=True)
    if args.stage == 'billing':
        return
    out.mkdir(parents=True, exist_ok=True)
    baseline_path = out / 'billing-before.json'
    if baseline_path.exists():
        baseline = json.loads(baseline_path.read_text())
    else:
        baseline = snapshot
        baseline_path.write_text(json.dumps(baseline, ensure_ascii=False, indent=2))
    unit = baseline['public_status']['quota_per_unit']
    fx = baseline['public_status']['usd_exchange_rate']
    initial_used = baseline['token_usage']['total_used']
    (out / 'prompt-v1.txt').write_text(PROMPT)
    rows = [json.loads(line) for line in (out / 'samples.jsonl').read_text().splitlines() if line.strip()]
    if len(rows) != 40 or len({row['sample_id'] for row in rows}) != 40:
        raise RuntimeError('Expected exactly 40 unique sample IDs')
    rows.sort(key=lambda row: (row['split'] != 'dev', row['sample_id']))
    log_path = out / 'labels.jsonl'
    pending_path = out / 'request-status.json'
    if pending_path.exists() and json.loads(pending_path.read_text()).get('status') != 'complete':
        raise RuntimeError('Previous request is unresolved: review before spending again')
    done = set()
    records = []
    if log_path.exists():
        records = [json.loads(line) for line in log_path.read_text().splitlines() if line.strip()]
        done = {row['sample_id'] for row in records}
    requests_done = len(done)
    for sample in rows:
        if sample['sample_id'] in done:
            continue
        if requests_done >= args.limit:
            break
        before = token_usage(key)
        spent_cny = (before['total_used'] - initial_used) / unit * fx
        if spent_cny < 0 or spent_cny + 2. > args.budget_cny:
            raise RuntimeError('Budget guard stopped the pilot before another request')
        if len(json.dumps(sample['state'])) > 20000:
            raise RuntimeError('Oversized evidence: review before billing')
        if len(sample['images']) != 2:
            raise RuntimeError('Expected two historical/current images')
        payload = {'model': MODEL, 'messages': messages(sample), 'stream': False,
                   'reasoning_effort': 'low', 'max_completion_tokens': 1000,
                   'response_format': {'type': 'json_object'}}
        pending_path.write_text(json.dumps({'status': 'pending', 'sample_id': sample['sample_id'],
                                           'time': utcnow(), 'quota_before': before['total_used']}))
        response, meta = request_json('/v1/chat/completions', key, payload)
        billing_error = None
        after = None
        billing_status = 'unknown'
        try:
            after = token_usage(key)
            for _ in range(3):
                if after['total_used'] != before['total_used']:
                    break
                time.sleep(2)
                after = token_usage(key)
            billing_status = 'observed_deduction' if after['total_used'] > before['total_used'] else 'pending_or_nonmonotonic'
        except Exception as error:
            billing_error = type(error).__name__
        settled = billing_status == 'observed_deduction'
        record = {'sample_id': sample['sample_id'], 'split': sample['split'], 'time': utcnow(),
                  'requested_model': MODEL, 'reasoning_effort': 'low', 'image_detail': 'low',
                  'prompt_sha256': hashlib.sha256(PROMPT.encode()).hexdigest(),
                  'input_sha256': hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest(),
                  'transport': meta, 'quota_before': before['total_used'],
                  'quota_after': after['total_used'] if after else None,
                  'quota_delta': after['total_used'] - before['total_used'] if settled else None,
                  'billing_status': billing_status,
                  'label_status': 'unvalidated_model_pseudolabel'}
        if billing_error:
            record['billing_query_error'] = billing_error
        if response and meta.get('http_status') == 200:
            choices = response.get('choices', [])
            message = choices[0].get('message', {}) if choices else {}
            text = message.get('content')
            record.update(response_id=response.get('id'), returned_model=response.get('model'), usage=response.get('usage'),
                          finish_reason=choices[0].get('finish_reason') if choices else None,
                          raw_label_text=text)
            try:
                record['label'] = parse_label(text)
                record['valid_json_label'] = True
            except Exception as error:
                record['valid_json_label'] = False
                record['parse_error_type'] = type(error).__name__
        else:
            record['valid_json_label'] = False
        # Rewrite one small object, avoiding unsupported OSS append/truncate APIs.
        records.append(record)
        log_path.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in records))
        done.add(sample['sample_id'])
        requests_done += 1
        spent_cny = (after['total_used'] - initial_used) / unit * fx if settled else None
        print(json.dumps({'completed': requests_done, 'sample_id': sample['sample_id'],
                          'valid': record['valid_json_label'], 'http_status': meta.get('http_status'),
                          'usage': record.get('usage'), 'quota_delta': record['quota_delta'],
                          'billing_status': billing_status,
                          'cumulative_platform_credit_cny': round(spent_cny, 8) if spent_cny is not None else None}, ensure_ascii=False), flush=True)
        (out / 'billing-after.json').write_text(json.dumps(
            {'time': utcnow(), 'token_usage': after, 'quota_per_unit': unit,
             'billing_status': billing_status,
             'usd_exchange_rate': fx, 'total_quota_delta': after['total_used'] - initial_used if settled else None,
             'platform_credit_usd': (after['total_used'] - initial_used) / unit if settled else None,
             'platform_credit_cny': spent_cny}, ensure_ascii=False, indent=2))
        pending_path.write_text(json.dumps({'status': 'complete' if settled else 'billing_unresolved',
                                           'sample_id': sample['sample_id'], 'time': utcnow()}))
        if not settled or billing_error or meta.get('http_status') != 200 or not record['valid_json_label']:
            print('STOPPED_FOR_REVIEW_NO_AUTOMATIC_RETRY', flush=True)
            break
    key = None


if __name__ == '__main__':
    main()
