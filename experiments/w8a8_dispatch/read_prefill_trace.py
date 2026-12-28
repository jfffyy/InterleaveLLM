"""统计 profile_prefill.py 的单流内核时间线。Nsight Systems 需开启节点跟踪。"""
import argparse
from collections import Counter
from contextlib import closing
from pathlib import Path
import sqlite3
from statistics import median

from bench_engine import save


def timeline(events):
    """每个事件依次给出内核开始、结束、CPU 启动调用开始、调用编号、流编号，单位 ns。"""
    if not events or len({row[4] for row in events}) != 1:
        raise ValueError("需要同一条 CUDA 流的非空内核时间线")
    busy = gaps = late = 0
    previous = events[0][0]
    for start, end, launch, _, _ in events:
        if start < previous or end < start:
            raise ValueError("内核时间区间重叠或顺序异常")
        busy += end - start
        gaps += start - previous
        # 只计前一个内核结束后，CPU 尚未进入下一次启动 API 的那一段。
        late += max(0, min(launch, start) - previous)
        previous = end
    return dict(kernels=len(events), launches=len({row[3] for row in events}),
                kernel_ms=busy/1e6, gap_ms=gaps/1e6, before_launch_ms=late/1e6)


def collect(path):
    rows, counts, reference = [], Counter(), None
    # 按 CPU 调用所在的 NVTX 区间关联内核，避免时钟偏差导致最后一个 GPU 事件丢失。
    sql = """
        SELECT k.start, k.end, r.start, k.correlationId, k.streamId, k.shortName
          FROM CUPTI_ACTIVITY_KIND_RUNTIME r
          JOIN CUPTI_ACTIVITY_KIND_KERNEL k ON r.correlationId = k.correlationId
         WHERE r.start >= ? AND r.start < ? AND r.globalTid = ?
         ORDER BY k.start
    """
    with closing(sqlite3.connect(path.resolve().as_uri()+"?mode=ro", uri=True)) as db:
        ranges = db.execute("""
            SELECT text, start, end, globalTid FROM NVTX_EVENTS
             WHERE text IN ('prefill_eager','prefill_graph') ORDER BY start
        """)
        for label, start, end, tid in ranges:
            mode = label.removeprefix("prefill_")
            events = db.execute(sql, (start, end, tid)).fetchall()
            names = [row[5] for row in events]
            if reference is None:
                reference = names
            if names != reference:
                raise ValueError("两组内核序列不同，请检查导出是否完整、是否打开节点跟踪")
            stats = timeline([row[:5] for row in events])
            if mode == "graph" and stats["launches"] != 1:
                raise ValueError("图重放区间应只包含一次图启动")
            counts[mode] += 1
            rows.append(dict(mode=mode, sample=counts[mode], **stats))
    if not counts["eager"] or counts["eager"] != counts["graph"]:
        raise ValueError("需要成对的 Eager 和 Graph 时间线")
    summary = []
    for mode in ("eager", "graph"):
        group = [row for row in rows if row["mode"] == mode]
        summary.append(dict(mode=mode, samples=len(group), **{
            k: median(row[k] for row in group) for k in group[0] if k not in ("mode", "sample")
        }))
    return rows, summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sqlite", type=Path)
    path = parser.parse_args().sqlite
    rows, summary = collect(path)
    save(path.with_suffix(".timeline.csv"), rows)
    save(path.with_suffix(".summary.csv"), summary)
    for item in summary:
        print(item)
