#!/usr/bin/env python3
"""Summarize a completed labeling pilot locally, without network or credentials.

Inputs: samples.jsonl, manifest.json, labels.jsonl, billing-before.json,
billing-after.json. Outputs: summary.json and 中文费用报告.txt.
Currency figures represent observed platform-credit deductions, not invoices
or the user's historical cash purchase price. No model output is a gold label.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
from decimal import Decimal, ROUND_HALF_UP
import hashlib
import json
import math
from pathlib import Path
import statistics


CHOICES = {
    "event_type": {"normal", "contact_phase", "possible_deviation", "possible_stall", "unclear"},
    "replan": {"continue", "replan", "unknown"},
    "next_check": {"check_10", "check_40", "unknown"},
    "solver_budget": {"steps_5", "steps_10", "unknown"},
    "evidence": {"sufficient", "uncertain"},
}
TEXT_FIELDS = ("observation", "replan_reason", "next_check_reason", "solver_reason")
OBSERVED_COEFFICIENT = Decimal("0.05883")
CACHE_MULTIPLIER = Decimal("0.05")
OUTPUT_MULTIPLIER = Decimal("5")
SCALES = (2000, 10000, 20000)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def finite_number(value):
    return type(value) in (int, float) and math.isfinite(value)


def dec(value):
    require(finite_number(value), "Expected a finite numeric accounting field")
    return Decimal(str(value))


def number(value, places=10):
    if value is None:
        return None
    return float(round(value, places))


def load_jsonl(path):
    rows, errors = [], []
    for lineno, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError("Expected object")
            rows.append(value)
        except (ValueError, TypeError) as error:
            errors.append({"line": lineno, "error_type": type(error).__name__})
    return rows, errors


def parse_label(row):
    text = row.get("raw_label_text")
    if not isinstance(text, str):
        return False, False, None, "missing_raw_label_text"
    cleaned = text.strip()
    if cleaned.startswith("```"):
        if "\n" not in cleaned or "```" not in cleaned[3:]:
            return False, False, None, "invalid_code_fence"
        cleaned = cleaned.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    try:
        value = json.loads(cleaned)
    except (ValueError, TypeError):
        return False, False, None, "json_parse_error"
    if not isinstance(value, dict):
        return True, False, None, "json_not_object"
    if any(not isinstance(value.get(field), str) or value[field] not in allowed for field, allowed in CHOICES.items()):
        return True, False, value, "invalid_choice"
    if any(not isinstance(value.get(field), str) for field in TEXT_FIELDS):
        return True, False, value, "invalid_explanation"
    evidence = value.get("visual_evidence")
    if not isinstance(evidence, list) or not evidence or not all(isinstance(item, str) for item in evidence):
        return True, False, value, "invalid_visual_evidence"
    if row.get("label") != value:
        return True, False, value, "stored_label_differs_from_raw_response"
    return True, True, value, None


def usage_fields(row):
    usage = row.get("usage")
    if not isinstance(usage, dict):
        return {key: None for key in ("input", "output", "total", "cached", "reasoning", "cache_write")}
    prompt_details = usage.get("prompt_tokens_details") or usage.get("input_tokens_details") or {}
    output_details = usage.get("completion_tokens_details") or usage.get("output_tokens_details") or {}
    fields = {"input": usage.get("prompt_tokens", usage.get("input_tokens")),
              "output": usage.get("completion_tokens", usage.get("output_tokens")),
              "total": usage.get("total_tokens"),
              "cached": prompt_details.get("cached_tokens", usage.get("cache_read_input_tokens")),
              "reasoning": output_details.get("reasoning_tokens"),
              "cache_write": prompt_details.get("cache_write_tokens", prompt_details.get("cached_creation_tokens", usage.get("cache_creation_input_tokens")))}
    for key, value in fields.items():
        if type(value) is not int or value < 0:
            fields[key] = None
    return fields


def rounded_quota(input_tokens, output_tokens, cached_tokens):
    weighted = Decimal(input_tokens - cached_tokens) + CACHE_MULTIPLIER * cached_tokens + OUTPUT_MULTIPLIER * output_tokens
    return int((weighted * OBSERVED_COEFFICIENT).quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def percentile(values, fraction):
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    low, high = math.floor(position), math.ceil(position)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def elapsed_seconds(before, after):
    try:
        start = datetime.fromisoformat(before["time"].replace("Z", "+00:00"))
        end = datetime.fromisoformat(after["time"].replace("Z", "+00:00"))
        return round((end - start).total_seconds(), 3)
    except (ValueError, TypeError, KeyError, AttributeError):
        return None


def build_summary(directory):
    paths = {name: directory / name for name in (
        "samples.jsonl", "manifest.json", "labels.jsonl", "billing-before.json", "billing-after.json")}
    for name, path in paths.items():
        require(path.is_file(), "Missing input: " + name)
    samples, sample_errors = load_jsonl(paths["samples.jsonl"])
    labels, log_errors = load_jsonl(paths["labels.jsonl"])
    require(not sample_errors, "Malformed sample JSONL; cannot define the expected sample set")
    manifest = json.loads(paths["manifest.json"].read_text())
    before = json.loads(paths["billing-before.json"].read_text())
    after = json.loads(paths["billing-after.json"].read_text())
    status = before["public_status"]
    unit, fx = dec(status["quota_per_unit"]), dec(status["usd_exchange_rate"])
    require(unit == 500000 and status.get("currency_type") == "USD", "Unexpected billing unit/currency; review manually")
    require(fx > 0, "Invalid platform exchange rate")
    require(dec(after["quota_per_unit"]) == unit, "Quota conversion changed during the run")
    start_used = dec(before["token_usage"]["total_used"])
    end_usage = after.get("token_usage") or {}
    end_used = dec(end_usage["total_used"]) if finite_number(end_usage.get("total_used")) else None
    snapshot_delta = end_used - start_used if end_used is not None else None
    warnings = []
    if snapshot_delta is not None and snapshot_delta < 0:
        warnings.append("总用量倒退，账单区间不可用。")
        snapshot_delta = None
    if dec(after["usd_exchange_rate"]) != fx:
        warnings.append("前后快照汇率不同；人民币统一使用开始快照汇率，只作额度折算。")
    if log_errors:
        warnings.append("labels.jsonl 存在损坏行，其请求和扣费可能未完整统计。")
    ids = [sample.get("sample_id") for sample in samples]
    require(all(isinstance(item, str) for item in ids) and len(set(ids)) == len(ids), "Invalid or duplicate sample IDs")
    expected = set(ids)
    if len(samples) != manifest.get("sample_count"):
        warnings.append("样例数量与 manifest 不一致。")
    sample_bytes = paths["samples.jsonl"].read_bytes()
    sample_hash_ok = hashlib.sha256(sample_bytes).hexdigest() == manifest.get("samples_jsonl_sha256")
    if not sample_hash_ok:
        warnings.append("samples.jsonl 哈希与准备阶段记录不一致。")
    sample_splits = {sample["sample_id"]: sample.get("split") for sample in samples}
    require(all(split in {"dev", "holdout"} for split in sample_splits.values()), "Invalid sample split")
    records, latest, all_seen = [], {}, Counter()
    gaps, invalid_quota_rows = [], []
    previous_after = start_used
    for index, row in enumerate(labels, 1):
        sid = row.get("sample_id")
        if not isinstance(sid, str):
            sid = "invalid-sample-id-at-request-" + str(index)
        all_seen[sid] += 1
        json_ok, schema_ok, label, label_error = parse_label(row)
        transport = row.get("transport") or {}
        http_ok = transport.get("http_status") == 200
        valid = bool(http_ok and schema_ok and row.get("valid_json_label") is True)
        tokens = usage_fields(row)
        token_errors = []
        if tokens["input"] is not None and tokens["cached"] is not None and tokens["cached"] > tokens["input"]:
            token_errors.append("cached_exceeds_input")
        if all(tokens[k] is not None for k in ("input", "output", "total")) and tokens["input"] + tokens["output"] != tokens["total"]:
            token_errors.append("total_token_mismatch")
        if tokens["output"] is not None and tokens["reasoning"] is not None and tokens["reasoning"] > tokens["output"]:
            token_errors.append("reasoning_exceeds_output")
        qb = dec(row["quota_before"]) if finite_number(row.get("quota_before")) else None
        qa = dec(row["quota_after"]) if finite_number(row.get("quota_after")) else None
        qd = dec(row["quota_delta"]) if finite_number(row.get("quota_delta")) else None
        quota_valid = (row.get("billing_status") == "observed_deduction" and qb is not None and qa is not None
                       and qd is not None and qd >= 0 and qa - qb == qd)
        if not quota_valid:
            invalid_quota_rows.append(index)
            qd = None
        if qb is not None and previous_after is not None and qb != previous_after:
            gaps.append({"before_request": index, "sample_id": sid,
                         "quota_delta": number(qb - previous_after), "kind": "between_recorded_requests"})
        previous_after = qa
        usable_formula = (qd is not None and not token_errors and
                          all(tokens[k] is not None for k in ("input", "output", "cached")) and
                          tokens["cache_write"] in (None, 0))
        predicted = rounded_quota(tokens["input"], tokens["output"], tokens["cached"]) if usable_formula else None
        no_cache = rounded_quota(tokens["input"], tokens["output"], 0) if usable_formula else None
        seconds = transport.get("seconds")
        seconds = seconds if finite_number(seconds) and seconds >= 0 else None
        item = {"request_index": index, "sample_id": sid, "split": row.get("split"),
                "known_sample_id": sid in expected, "http_status": transport.get("http_status"),
                "json_parseable": json_ok, "valid_json_label": valid, "label_error": label_error,
                "finish_reason": row.get("finish_reason"), "api_seconds": seconds,
                "requested_model": row.get("requested_model"), "returned_model": row.get("returned_model"),
                "prompt_sha256": row.get("prompt_sha256"), "tokens": tokens, "token_errors": token_errors,
                "usage_top_level_fields": sorted(row["usage"]) if isinstance(row.get("usage"), dict) else [],
                "quota_before": number(qb), "quota_after": number(qa), "quota_delta": number(qd),
                "billing_status": row.get("billing_status"), "billing_query_error": row.get("billing_query_error"),
                "platform_credit_usd": number(qd / unit) if qd is not None else None,
                "platform_credit_cny": number(qd / unit * fx) if qd is not None else None,
                "observed_formula_predicted_quota": predicted,
                "observed_formula_matches": qd == predicted if predicted is not None else None,
                "no_cache_quota_if_formula_confirmed": no_cache,
                "decisions": {field: label[field] for field in CHOICES} if valid else None}
        records.append(item)
        if sid in expected:
            latest[sid] = item
            if row.get("split") != sample_splits[sid]:
                warnings.append("样例 " + sid + " 的开发/留出划分不一致。")
    if previous_after is not None and end_used is not None and previous_after != end_used:
        gaps.append({"after_last_request": True, "quota_delta": number(end_used - previous_after), "kind": "after_recorded_requests"})
    known_deltas = [Decimal(str(r["quota_delta"])) for r in records if r["quota_delta"] is not None]
    observed_sum = sum(known_deltas, Decimal(0))
    difference = snapshot_delta - observed_sum if snapshot_delta is not None else None
    accounting_complete = (bool(records) and not invalid_quota_rows and not log_errors and snapshot_delta is not None
                           and difference == 0 and not gaps)
    if gaps or difference not in (None, 0):
        warnings.append("发现请求记录之间或总账单与逐条扣费之间的差额，可能涉及同一令牌的其他请求、延迟结算或缺失记录。")
    if invalid_quota_rows or snapshot_delta is None:
        warnings.append("部分账单尚未确认，不把未知费用记为零。")
    duplicates = {str(k): v for k, v in all_seen.items() if v > 1}
    unknown_ids = [str(k) for k in all_seen if k not in expected]
    if duplicates or unknown_ids:
        warnings.append("存在重复或不在样例清单内的请求；总费用包含这些请求，按唯一有效样例核算均价。")
    if any(r["token_errors"] for r in records):
        warnings.append("部分接口 token 计量字段不一致，已在逐条记录中标出。")
    valid_latest = [row for row in latest.values() if row["valid_json_label"]]
    distributions = {field: dict(Counter(row["decisions"][field] for row in valid_latest)) for field in CHOICES}
    token_totals, coverage = {}, {}
    for field in ("input", "output", "total", "cached", "reasoning", "cache_write"):
        values = [row["tokens"][field] for row in records if row["tokens"][field] is not None]
        token_totals[field] = sum(values)
        coverage[field] = len(values)
    timing = [row["api_seconds"] for row in records if row["api_seconds"] is not None]
    valid_count = len(valid_latest)
    complete = (len(expected) == 40 and len(latest) == 40 and valid_count == 40 and not unknown_ids
                and not log_errors and sample_hash_ok)
    total_usd = snapshot_delta / unit if snapshot_delta is not None else None
    total_cny = total_usd * fx if total_usd is not None else None
    # Extrapolate the whole observed pilot cost, including any failed/repeated
    # requests, per successfully produced unique sample. No hidden free retries.
    projections = None
    if accounting_complete and valid_count:
        projections = [{"samples": n, "platform_credit_usd": number(total_usd / valid_count * n),
                        "platform_credit_cny": number(total_cny / valid_count * n)} for n in SCALES]
    formula_all = (bool(records) and accounting_complete and
                   all(row["observed_formula_matches"] is True for row in records))
    if records and not formula_all:
        warnings.append("未证实所有请求适用同一观测倍率，不能套用统一单价推算无缓存费用；不同线路或计价行为可能造成单条费用变化。")
    no_cache_projection = None
    if formula_all and valid_count:
        total_no_cache = sum(row["no_cache_quota_if_formula_confirmed"] for row in records)
        no_cache_projection = {
            "pilot_quota": total_no_cache,
            "pilot_platform_credit_cny": number(Decimal(total_no_cache) / unit * fx),
            "scales": [{"samples": n, "platform_credit_cny": number(Decimal(total_no_cache) / unit * fx / valid_count * n)} for n in SCALES],
            "assumption": "Keep the observed token lengths and fitted quota coefficient, replace cached input tokens by uncached tokens, and round each request. This is a conditional scenario, not an account-tier claim or a future price guarantee.",
        }
    # Do not expose a conditional no-cache amount unless every observed request
    # matches the formula and the accounting sequence reconciles.
    if not formula_all:
        for row in records:
            row.pop("no_cache_quota_if_formula_confirmed", None)
    costs = [row["platform_credit_cny"] for row in records if row["platform_credit_cny"] is not None]
    cost_stats = {
        "covered_requests": len(costs), "min_cny": min(costs) if costs else None,
        "median_cny": statistics.median(costs) if costs else None,
        "p90_cny": percentile(costs, .9), "max_cny": max(costs) if costs else None,
        "note": "Observed per-request platform-credit costs in a small pilot; variation can include token lengths, cache effects, and routing/pricing differences. P90 is not a confidence bound or a guarantee.",
    }
    p90_projection = None
    if accounting_complete and costs:
        p90_projection = [{"samples": n, "platform_credit_cny": number(Decimal(str(cost_stats["p90_cny"])) * n)} for n in SCALES]
    split_summary = {}
    for split in sorted(set(sample_splits.values())):
        selected = [sid for sid in expected if sample_splits[sid] == split]
        split_summary[split] = {"expected": len(selected), "attempted": sum(sid in latest for sid in selected),
                                "valid_labels": sum(sid in latest and latest[sid]["valid_json_label"] for sid in selected)}
    summary = {
        "schema": "jev-label-pilot-cost-summary-v1", "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_directory": str(directory), "complete_40_valid_labels": complete,
        "counts": {"expected_unique_samples": len(expected), "request_records": len(records),
                   "completed_unique_ids": len(latest), "http_200_requests": sum(r["http_status"] == 200 for r in records),
                   "json_parseable_requests": sum(r["json_parseable"] for r in records),
                   "valid_label_requests": sum(r["valid_json_label"] for r in records),
                   "valid_unique_labels": valid_count, "error_requests": sum(not r["valid_json_label"] for r in records),
                   "malformed_log_lines": len(log_errors), "known_billing_requests": len(known_deltas)},
        "missing_sample_ids": sorted(expected - set(latest)), "duplicate_ids": duplicates, "unknown_sample_ids": unknown_ids,
        "malformed_log_details": log_errors, "splits": split_summary,
        "label_distributions": distributions,
        "model_settings": {"requested_models": dict(Counter(str(r.get("requested_model")) for r in labels)),
                           "returned_models": dict(Counter(str(r.get("returned_model")) for r in labels)),
                           "reasoning_efforts": dict(Counter(str(r.get("reasoning_effort")) for r in labels)),
                           "image_details": dict(Counter(str(r.get("image_detail")) for r in labels)),
                           "prompt_versions": dict(Counter(str(r.get("prompt_sha256")) for r in labels))},
        "tokens": {"totals": token_totals, "coverage_requests": coverage,
                   "cached_input_fraction": token_totals["cached"] / token_totals["input"] if token_totals["input"] else None,
                   "note": "Reasoning tokens, when reported, are a subset of completion tokens, not an additional chargeable token total."},
        "timing": {"api_seconds_total": round(sum(timing), 3), "api_seconds_mean": round(statistics.mean(timing), 3) if timing else None,
                   "api_seconds_median": round(statistics.median(timing), 3) if timing else None,
                   "api_seconds_p90": round(percentile(timing, .9), 3) if timing else None,
                   "coverage_requests": len(timing), "billing_interval_wall_seconds": elapsed_seconds(before, after),
                   "note": "API durations exclude preparation and account queries; the billing wall interval can include manual pauses."},
        "billing": {"quota_per_usd": int(unit), "platform_usd_cny_exchange_rate": number(fx),
                    "currency_basis": "Platform-credit deduction; not an invoice or historical cash purchase cost.",
                    "quota_before": number(start_used), "quota_after": number(end_used),
                    "snapshot_quota_delta": number(snapshot_delta), "sum_recorded_quota_delta": number(observed_sum),
                    "unexplained_quota_difference": number(difference), "accounting_complete": accounting_complete,
                    "gaps": gaps, "unresolved_request_indices": invalid_quota_rows,
                    "platform_credit_usd": number(total_usd), "platform_credit_cny": number(total_cny),
                    "mean_per_valid_unique_label_cny": number(total_cny / valid_count) if total_cny is not None and valid_count else None,
                    "mean_per_recorded_request_cny": number(total_cny / len(records)) if total_cny is not None and records else None,
                    "concurrency_note": "Token usage is cumulative across this API key. Zero gaps do not independently rule out overlapping requests within a measured request interval."},
        "observed_formula_check": {"formula": "round_half_up((input - cached + 0.05 * cached + 5 * output) * 0.05883)",
                                   "matching_requests": sum(r["observed_formula_matches"] is True for r in records),
                                   "checked_requests": sum(r["observed_formula_matches"] is not None for r in records),
                                   "all_requests_match_and_reconcile": formula_all,
                                   "note": "An empirical arithmetic check; it does not identify or change the account routing group."},
        "same_format_observed_cache_projections": projections,
        "observed_per_request_cost_statistics": cost_stats,
        "observed_p90_per_request_scenario": p90_projection,
        "conditional_no_cache_projection": no_cache_projection,
        "projection_scope": "API initial labeling only, with the same two low-detail images, state format, prompt, response lengths, and observed billing behavior. Observed projections include cache effects. Excludes full-video screening, simulator branches, manual review, training, and additional prompt experiments.",
        "label_status": "Provisional model recommendations; JSON validity is not annotation accuracy or robot task success.",
        "source_hashes": {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in paths.items()},
        "sample_hash_matches_manifest": sample_hash_ok,
        "warnings": list(dict.fromkeys(warnings)), "requests": records,
    }
    return summary


def money(value):
    return "未确认" if value is None else f"{value:.6f}"


def distribution(values):
    return "；".join(f"{key} {count}" for key, count in sorted(values.items())) or "无有效标注"


def chinese_report(summary):
    counts, billing, tokens, timing = summary["counts"], summary["billing"], summary["tokens"]["totals"], summary["timing"]
    lines = [
        "JEV 40 条 API 试标：费用与结果记录", "",
        f"已记录 {counts['completed_unique_ids']}/{counts['expected_unique_samples']} 个唯一样例，共 {counts['request_records']} 次请求。",
        f"JSON 及字段校验通过：{counts['valid_unique_labels']} 个唯一样例；错误请求：{counts['error_requests']}；损坏日志行：{counts['malformed_log_lines']}。",
        "模型：" + distribution(summary["model_settings"]["returned_models"]),
        "推理档位：" + distribution(summary["model_settings"]["reasoning_efforts"]) + "；图像 detail：" + distribution(summary["model_settings"]["image_details"]),
        "", "一、实际额度扣费",
        f"本次账单区间扣费：${money(billing['platform_credit_usd'])}，折合 ¥{money(billing['platform_credit_cny'])}。",
        f"每个有效唯一样例平均：¥{money(billing['mean_per_valid_unique_label_cny'])}。",
        f"换算：额度差 ÷ {billing['quota_per_usd']} × {billing['platform_usd_cny_exchange_rate']}。",
        "以上为平台额度扣费及平台汇率折算，不是实付充值金额或发票金额；不包含此前单独的连通性测试。",
        f"逐条额度合计：{billing['sum_recorded_quota_delta']}；首尾快照额度差：{billing['snapshot_quota_delta']}；未解释差额：{billing['unexplained_quota_difference']}。",
        "对账：" + ("逐条记录与首尾快照一致。" if billing["accounting_complete"] else "存在未确认项，不能视为完整对账。"),
        "同一令牌如果同时有其他请求，可能影响扣费归因；逐条间隙已单独检查。",
        "", "二、用量与耗时",
        f"输入 {tokens['input']:,} token，其中缓存 {tokens['cached']:,}；输出 {tokens['output']:,}，其中推理 {tokens['reasoning']:,}。",
        "推理 token 已包含在输出中，不重复相加；缺失字段的覆盖数见 summary.json。",
        f"API 请求累计 {timing['api_seconds_total']:.3f} 秒；平均 {timing['api_seconds_mean']} 秒；中位数 {timing['api_seconds_median']} 秒。",
        f"账单区间墙钟时间 {timing['billing_interval_wall_seconds']} 秒，可能包含查询、人工检查与暂停。",
        "", "三、同格式初标费用外推（保留本次缓存效果）",
    ]
    projections = summary["same_format_observed_cache_projections"]
    if projections:
        lines.extend(f"{row['samples']:,} 条：约 ¥{row['platform_credit_cny']:.4f}（${row['platform_credit_usd']:.4f} 平台额度）。" for row in projections)
    else:
        lines.append("账单未完整确认或尚无有效样例，暂不外推。")
    lines += ["按相同两帧图像、状态和输出长度估算，未来缓存命中和平台价格变化会影响费用。",
              "不包含全视频筛片、仿真验证、人工复核、训练及额外调 prompt 的成本。"]
    cost_stats = summary["observed_per_request_cost_statistics"]
    lines += [f"本次单条请求费用：最小 ¥{money(cost_stats['min_cny'])}，中位数 ¥{money(cost_stats['median_cny'])}，P90 ¥{money(cost_stats['p90_cny'])}，最大 ¥{money(cost_stats['max_cny'])}。"]
    if summary["observed_p90_per_request_scenario"]:
        lines.append("分位数参考情景：假设每条一次请求，均取本次单条费用 P90：")
        lines.extend(f"{row['samples']:,} 条：约 ¥{row['platform_credit_cny']:.4f}。" for row in summary["observed_p90_per_request_scenario"])
        lines.append("P90 可能低于被少数高价请求拉高的均值，因此不是保守预算、置信上界或费用保证；线路、缓存和长度变化可能改变结果。")
    formula = summary["observed_formula_check"]
    lines.append(f"观测倍率核对：{formula['matching_requests']}/{counts['request_records']} 次请求与公式四舍五入后的扣费匹配。")
    no_cache = summary["conditional_no_cache_projection"]
    if no_cache:
        lines += ["", "无缓存条件情景：全部请求匹配观测公式后，保持 token 数和倍率不变，仅取消缓存折扣。",
                  "这是条件估算，不代表已确认账户分组，也不是未来价格承诺。"]
        lines.extend(f"{row['samples']:,} 条：约 ¥{row['platform_credit_cny']:.4f}。" for row in no_cache["scales"])
    else:
        lines.append("未满足全部请求匹配且对账完整的条件，不提供无缓存金额。")
    labels = summary["label_distributions"]
    lines += ["", "四、初标分布",
              "是否重规划：" + distribution(labels["replan"]),
              "下次检查：" + distribution(labels["next_check"]),
              "求解预算：" + distribution(labels["solver_budget"]),
              "证据充分性：" + distribution(labels["evidence"]),
              "现象类型：" + distribution(labels["event_type"]),
              "这些是模型初标，不是经过仿真验证的最优标签；格式通过率不等于标注准确率。",
              "本轮固定使用一版提示词；没有开展多提示词准确率对比或模型训练。",
              "", "五、逐条请求费用", "样例 | 状态 | 输入/缓存/输出 token | API秒 | 折合人民币额度"]
    for row in summary["requests"]:
        t = row["tokens"]
        lines.append(f"{row['sample_id']} | {'有效' if row['valid_json_label'] else '需检查'} | "
                     f"{t['input']}/{t['cached']}/{t['output']} | {row['api_seconds']} | ¥{money(row['platform_credit_cny'])}")
    if summary["warnings"]:
        lines += ["", "需检查的事项"] + ["- " + item for item in summary["warnings"]]
    if billing["gaps"]:
        lines += ["", "请求间隙明细：", json.dumps(billing["gaps"], ensure_ascii=False)]
    lines += ["", "计费核对依据：",
              "https://doc.openlux.ai/en/reference/system?op=get-api-usage-token",
              "https://api.openlux.ai/api/status",
              "https://www.openlux.ai/api/pricing_new?view=detail&lang=en"]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    directory = args.directory.resolve()
    outputs = (directory / "summary.json", directory / "中文费用报告.txt")
    if not args.overwrite:
        require(not any(path.exists() for path in outputs), "Outputs already exist; pass --overwrite after review")
    summary = build_summary(directory)
    outputs[0].write_text(json.dumps(summary, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
    outputs[1].write_text(chinese_report(summary))
    print(json.dumps({"complete_40_valid_labels": summary["complete_40_valid_labels"],
                      "counts": summary["counts"],
                      "platform_credit_cny": summary["billing"]["platform_credit_cny"],
                      "accounting_complete": summary["billing"]["accounting_complete"],
                      "outputs": [str(path) for path in outputs]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
