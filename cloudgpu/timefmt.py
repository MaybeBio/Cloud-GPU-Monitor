from __future__ import annotations

from datetime import datetime, timedelta, timezone

CST = timezone(timedelta(hours=8), "CST")


def format_cst(value) -> str:
    """把 UTC/带时区时间显示为中国标准时间；日期只原样返回。"""
    if value is None or value == "":
        return "-"
    text = str(value).strip()
    if not text:
        return "-"
    if len(text) == 10 and text[4] == "-" and text[7] == "-":
        return text
    if text.isdigit():
        number = float(text)
        if number > 1e12:
            number /= 1000
        moment = datetime.fromtimestamp(number, timezone.utc)
    else:
        try:
            moment = datetime.fromisoformat(
                text.replace("Z", "+00:00")
            )
        except ValueError:
            return text
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(CST).strftime(
        "%Y-%m-%d %H:%M:%S CST"
    )
