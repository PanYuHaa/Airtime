"""流水线各阶段统一结果收集、统计落盘与退出码传播（C01）。"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class StageResult:
    """收集单个阶段内各视频的成功统计与失败明细。"""

    ok: dict[str, dict[str, Any]] = field(default_factory=dict)
    failed: list[dict[str, str]] = field(default_factory=list)

    def record_ok(self, vid: str, stats: dict[str, Any]) -> None:
        self.ok[vid] = stats

    def record_fail(self, vid: str, reason: str) -> None:
        self.failed.append({"video": vid, "reason": reason})


def finish(
    stage_name: str,
    out_dir: Path,
    result: StageResult,
    *,
    stats_filename: str | None = None,
    require_nonempty: bool = False,
) -> int:
    """写 `<stage>_stats.json`（含失败记录）并返回标准退出码（有失败返回 1，否则 0）。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    fname = stats_filename or f"{stage_name}_stats.json"
    doc: dict[str, Any] = dict(result.ok)
    if result.failed:
        doc["_failed"] = result.failed
    (out_dir / fname).write_text(
        json.dumps(doc, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    if result.failed:
        print(f"\n✗ [{stage_name}] {len(result.failed)} 条失败：", flush=True)
        for item in result.failed:
            print(f"  - {item['video']}: {item['reason']}", flush=True)
        return 1
    if require_nonempty and not result.ok:
        print(f"\n✗ [{stage_name}] 未处理任何视频", flush=True)
        return 1
    return 0
