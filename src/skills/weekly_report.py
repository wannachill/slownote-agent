"""只读周报技能：读取 → 按自然日聚合 → 标记漏记 → 给可行动的记录建议。"""

from collections import defaultdict
from datetime import timedelta

from src.graph.state import ReadRequest, TurnResult
from src.tools.contracts import ReadRecordTools


def generate_weekly_report(tools: ReadRecordTools, baby_id: str, period: ReadRequest, *, compare_previous: bool = False) -> TurnResult:
    rows = tools.list_records(baby_id, period)
    counts: dict = defaultdict(int)
    totals: dict = defaultdict(int)
    start, end = period["start_inclusive"], period["end_exclusive"]
    for row in rows:
        draft = row["draft"]
        day = draft["occurred_at"].astimezone(start.tzinfo).date()
        counts[day] += 1
        totals[day] += draft["value"]
    days = [start.date() + timedelta(days=n) for n in range((end.date() - start.date()).days)]
    coverage = len(counts)
    details = "\n".join(f"{day:%m-%d}：{counts[day]} 次 / {totals[day]} mL" if day in counts else f"{day:%m-%d}：无记录" for day in days)
    comparison = ""
    if compare_previous:
        if len(days) != 7:
            raise ValueError("weekly comparison needs seven calendar days")
        prior_start = start - timedelta(days=7)
        prior = tools.list_records(baby_id, {**period, "start_inclusive": prior_start, "end_exclusive": start})
        prior_days = {row["draft"]["occurred_at"].astimezone(start.tzinfo).date() for row in prior}
        if coverage == len(days) == len(prior_days):
            count_delta = len(rows) - len(prior)
            volume_delta = sum(totals.values()) - sum(row["draft"]["value"] for row in prior)
            change = f"已记录次数 {count_delta:+d}，记录量 {volume_delta:+g} mL；仅比较已登记数据，不推断健康情况。"
        else:
            change = "至少一周有缺记录日期，暂不判断趋势。"
        comparison = (
            f"\n\n对比前 7 个自然日（{prior_start:%Y-%m-%d} 至 {(start - timedelta(days=1)):%Y-%m-%d}，"
            f"覆盖 {len(prior_days)}/7 天）：{change}"
            "\n来源：本地 SQLite 喂养记录（MCP 只读）；按北京时间自然日汇总，不含今天。"
        )
    note = "建议先补齐或核对缺记录的日期，再做按日比较。" if coverage < len(days) else "可以对照每日记录核对喂养时间与数量；不据此判断健康情况。"
    summary = f"已记录 {len(rows)} 次、合计 {sum(totals.values())} mL" if rows else "这个窗口没有记录，不代表没有喂养"
    return {"status": "done", "text": f"喂养周报｜{start:%Y-%m-%d} – {days[-1]:%Y-%m-%d}\n{summary}｜覆盖 {coverage}/{len(days)} 天\n\n{details}{comparison}\n\n{note}"}
