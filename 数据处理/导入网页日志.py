"""检查评测助手导出的 XLSX / JSONL。默认离线预览，不读取助手回复做标签。"""
import argparse
import json
import os
from contextlib import closing
from hashlib import sha256
from pathlib import Path
from secrets import token_bytes
from tempfile import NamedTemporaryFile

from openpyxl import load_workbook
from .提取新日志 import HERE, local_key, project


def normalize(key):
    return str(key).strip().lower().replace("_", "")


def columns(data):
    row = {normalize(k): v for k, v in data.items()}
    if not {"tm", "traceid", "input"} <= row.keys():
        raise ValueError("缺少 tm、traceId 或 input，不能认定为原始查询导出。")
    return row


def records(path):
    if path.suffix.lower() == ".jsonl":
        with path.open(encoding="utf-8-sig") as f:
            for line in f:
                if line.strip():
                    yield columns(json.loads(line))
        return
    if path.suffix.lower() != ".xlsx":
        raise ValueError("仅接受 .xlsx 或 .jsonl 文件。")
    with closing(load_workbook(path, read_only=True, data_only=True, keep_links=False)) as wb:
        sheets = []
        for sheet in wb.worksheets:
            it = sheet.values
            keys = [normalize(k) for k in next(it, ())]
            if not {"tm", "traceid", "input"} <= set(keys):
                continue
            if any(keys.count(k) > 1 for k in ("tm", "traceid", "input", "conversationid", "sessionid")):
                raise ValueError("表头重复，请先核对导出文件。")
            sheets.append((keys, it))
        if len(sheets) != 1:
            raise ValueError("需恰好一张含 tm、traceId、input 的明细表。")
        keys, it = sheets[0]
        for values in it:
            if any(x is not None for x in values):
                yield dict(zip(keys, values))


def inspect(path, save=False):
    key = token_bytes(32)
    if save:
        HERE.mkdir(parents=True, exist_ok=True)
        key = local_key()
    seen, conflicts = {}, set()
    total = skipped = duplicates = 0
    for row in records(path):
        total += 1
        # 日期按原提取程序转为北京时间，缺会话号不得用 requestID 或 traceId 代替。
        row["tm"] = str(row.get("tm", ""))
        if not isinstance(row.get("input"), str) or not isinstance(row.get("traceid"), str):
            skipped += 1
            continue
        try:
            item = project(row, key)
        except (ValueError, OverflowError):
            item = None
        if item is None:
            skipped += 1
            continue
        uid = item["request_hash"]
        if uid not in seen:
            seen[uid] = item
            continue
        duplicates += 1
        prior = seen[uid]
        for field in ("input", "session_hash", "match_id"):
            if item[field] and prior[field] and prior[field] != item[field]:
                conflicts.add(uid)
            prior[field] = prior[field] or item[field]
    valid = [v for k,v in seen.items() if k not in conflicts]
    sessions = sum(r["session_hash"] is not None for r in valid)
    stats = dict(原始记录=total,过滤或格式异常=skipped,重复请求=duplicates,冲突请求组=len(conflicts),
                 待复核=len(valid),有会话号=sessions,缺会话号=len(valid)-sessions)
    if save and valid:
        with NamedTemporaryFile(dir=HERE,mode="wb") as f:
            digest = sha256()
            for row in valid:
                line = (json.dumps(row, ensure_ascii=False) + "\n").encode()
                f.write(line)
                digest.update(line)
            f.flush()
            dest = HERE / f"web_{digest.hexdigest()[:20]}.jsonl"
            os.link(f.name, dest)
        stats["输出"] = dest.name
    return stats


if __name__ == "__main__":
    os.umask(0o077)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("文件",type=Path)
    ap.add_argument("--保存", action="store_true", help="将脱敏候选写入 data/新日志，不并入训练集")
    args=ap.parse_args()
    try:
        print(json.dumps(inspect(args.文件,args.保存), ensure_ascii=False))
    except FileExistsError:
        ap.error("同一批候选已经保存，未覆盖。")
    except (OSError,ValueError,TypeError,AttributeError) as exc:
        ap.error(f"导入失败（{type(exc).__name__}），请核对文件格式和必需字段 tm、traceId、input。")
