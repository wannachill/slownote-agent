"""只读周报技能：读取 → 按自然日聚合 → 标记漏记 → 给可行动的记录建议。"""

from collections import defaultdict
from datetime import timedelta

from src.graph.state import ReadRequest, TurnResult
from src.tools.contracts import ReadRecordTools


def generate_weekly_report(tools: ReadRecordTools, baby_id: str, period: ReadRequest) -> TurnResult:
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
    note = "建议先补齐或核对缺记录的日期，再做按日比较。" if coverage < len(days) else "可以对照每日记录核对喂养时间与数量；不据此判断健康情况。"
    summary = f"已记录 {len(rows)} 次、合计 {sum(totals.values())} mL" if rows else "这个窗口没有记录，不代表没有喂养"
    return {"status": "done", "text": f"喂养周报｜{start:%Y-%m-%d} – {days[-1]:%Y-%m-%d}\n{summary}｜覆盖 {coverage}/{len(days)} 天\n\n{details}\n\n{note}"}
