"""在项目根目录运行 python -m 数据处理.提取新日志
默认只试北京时间 2026-12-22 19:00 起的一分钟。指定 --time 2026-12-22 可取整天，
也可重复传入 --time，或指定 --time '2026-12-22 19:00:00-19:10:00'。
使用现有日志脚本的配置、代理和重试策略。仅取 STARTER 主查询，单线程执行。
会话号缺失时 session_hash 为空，请先核对覆盖率再做会话隔离。问句仍须本机复核隐私。
"""

import sys

sys.dont_write_bytecode = True
import argparse
import hmac
import json
import os
from pathlib import Path
import re
from secrets import token_bytes
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
from tempfile import NamedTemporaryFile
import unicodedata

HERE = Path(__file__).resolve().parents[1] / "data/新日志"

RISK = re.compile(
    r"(?:\d[ .\-()]{0,4}){7,}|(?:[零〇一二三四五六七八九幺][ .\-]?){7,}|"
    r"(?:\b\d{1,3}\.){3}\d{1,3}\b|[@#\\<>\[\]{}]|https?\s*:|www\.|"
    r"\b[a-z0-9-]+\.(?:com|cn|org|net|io|cc|me)\b|[a-z0-9_\-/=]{18,}|"
    r"微信|电话|手机号|身份证|支付宝|密码|密钥|验证码|住址|地址|邮箱|账户|账号|"
    r"联系我|我叫|我住|加我|我的名字|银行卡|车牌|qq|vx号|token|cookie|authorization|"
    r"api[_ -]?key|bearer|(?:conversation|session|user|trace|request)[_ -]?id|password|"
    r"联系号码|收货人|电子邮件|access[_ -]?key|secret",
    re.I,
)


def first(row, *keys):
    for key in keys:
        value = row.get(key)
        if type(value) in (str, int) and str(value).strip().lower() not in {
            "",
            "null",
            "none",
            "-",
            "undefined",
        }:
            return str(value).strip()
    return ""


def project(row, key):
    trace = first(row, "traceid", "traceId")
    text = first(row, "input")
    check = unicodedata.normalize("NFKC", text)
    if (
        not trace
        or not (1 <= len(text) <= 160)
        or not text.isprintable()
        or RISK.search(check)
        or RISK.search(re.sub(r"\s+", "", check))
    ):
        return None

    def digest(domain, raw):
        return hmac.digest(key, (domain + "\0" + raw).encode(), "sha256").hex() if raw else None

    # 缺少稳定会话号时不拿请求号替代。
    session = first(
        row,
        "conversation_id",
        "conversationId",
        "conversationid",
        "sessionId",
        "session_id",
        "sessionid",
    )
    if any(len(value) >= 6 and value in text for value in (trace, session)):
        return None
    if session == trace or not session.strip("0-_"):
        session = ""
    match = first(row, "matchId", "match_id", "matchid")
    if match in {trace, session} or re.fullmatch(r"1[3-9]\d{9}|\d{17}[\dXx]", match):
        match = ""
    observed = datetime.fromisoformat(row["tm"].replace("Z", "+00:00"))
    zone = ZoneInfo("Asia/Shanghai")
    observed = observed.astimezone(zone) if observed.tzinfo else observed.replace(tzinfo=zone)
    return dict(
        input=text,
        tm=observed.isoformat(timespec="seconds"),
        request_hash=digest("request", trace),
        session_hash=digest("session", session),
        match_id=match if re.fullmatch(r"[A-Za-z0-9_-]{1,40}", match) else None,
    )


def local_key():
    # 首次有记录时创建本地随机盐，权限 0600。不要对外分发。
    path = HERE / ".hash_salt"
    if not path.exists():
        with path.open("xb") as f:
            f.write(token_bytes(32))
    if path.is_symlink() or path.stat().st_mode & 0o077 or path.stat().st_size != 32:
        raise RuntimeError("local salt unavailable")
    return path.read_bytes()


def main_query(source, kind, gid):
    query = source.replace_query_gid(source.QUERIES[kind]["main"], gid)
    # 在聚合前取会话号。stats 只保留分组字段，fields 再将其传给本机脱敏。
    stats, fields = "| stats count() by traceid,tm,", "| fields traceid,tm,"
    if (
        query.count(stats) != 1
        or query.count(fields) != 1
        or query.index(stats) > query.index(fields)
    ):
        raise ValueError("请先核对主查询")
    parse = r'| parse "\"(?:sys\.)?conversation(?:_id|Id)\"\s*\:\s*\"(?<conversation_id>[A-Za-z0-9_-]{1,128})\""'
    query = query.replace(stats, parse + "\n" + stats + "conversation_id,")
    return query.replace(fields, fields + "conversation_id,")


def extract(target, kinds):
    from . import log_fetch_parse as source

    args = source.build_parser().parse_args([])
    queries = {kind: main_query(source, kind, args.gid) for kind in kinds}
    cfg = source.Config(
        base_url=source.normalize_base_url(args.base_url),
        search_sheet="search/sheets/",
        authorization=args.api_key.strip(),
        query_map=queries,
        target_date=target,
    )
    service = source.AgentLogAnalysisService(cfg)
    _, begin, end = service.resolve_target_range()
    label = (
        f"{begin:%Y%m%d}"
        if end - begin == timedelta(days=1) and begin.hour == begin.minute == begin.second == 0
        else f"{begin:%Y%m%d_%H%M%S}-{end:%Y%m%d_%H%M%S}"
    )
    destination = HERE / f"inputs_{label}.jsonl"
    if destination.exists():
        raise FileExistsError
    seen = set()
    key = None
    excluded = sessions = 0
    with service.session, NamedTemporaryFile(mode="w", dir=HERE, encoding="utf8") as output:
        t = begin
        while t < end:
            right = min(t + timedelta(minutes=cfg.interval_minutes), end)
            lo, hi = map(service.to_epoch_millis, (t, right))
            window = {}
            for query in queries.values():
                # 与原脚本一致传入右边界，在本机按左闭右开窗口去除边界重复。
                rows = service.fetch_all_rows(query, f"{lo},{hi}")
                for row in service.filter_main_rows(rows):
                    if key is None:
                        key = local_key()
                    safe = project(row, key)
                    if safe is None:
                        excluded += 1
                        continue
                    if not t <= datetime.fromisoformat(safe["tm"]) < right:
                        continue
                    rid = safe["request_hash"]
                    if rid not in seen:
                        prior = window.setdefault(rid, safe)
                        for field in ("session_hash", "match_id"):
                            prior[field] = prior[field] or safe[field]
            for row in window.values():
                seen.add(row["request_hash"])
                sessions += row["session_hash"] is not None
                output.write(json.dumps(row, ensure_ascii=False) + "\n")
            t = right
        if seen:
            output.flush()
            os.fsync(output.fileno())
            os.link(output.name, destination)
    print(
        json.dumps(
            dict(
                window=label,
                saved=len(seen),
                session_present=sessions,
                flagged_before_dedup=excluded,
            ),
            ensure_ascii=False,
        )
    )


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--time", action="append", help="北京时间，左闭右开")
    parser.add_argument(
        "--query",
        nargs="+",
        choices=["video", "miguvideo", "out"],
        default=["video", "miguvideo", "out"],
    )
    args = parser.parse_args()
    HERE.mkdir(exist_ok=True, parents=True)
    for target in args.time or ["2026-12-22 19:00:00-19:01:00"]:
        try:
            extract(target, list(dict.fromkeys(args.query)))
        except Exception as exc:
            cause = exc.__cause__
            response = getattr(cause, "response", None)
            code = getattr(response, "status_code", None)
            print(json.dumps(dict(error=type(exc).__name__, http=code, saved=0)), file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
