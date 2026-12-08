"""骨架段切分与 GEM-X 推理窗口合并（M1 与 M3F 共用单一实现）。"""
from __future__ import annotations


def split_segments(
    status: list[str],
    min_frames: int,
) -> tuple[list[tuple[int, int]], list[int]]:
    """按连续 ``status == "skeleton"`` 切段，并将长度不足 ``min_frames`` 的碎段降为 ``track_only``。

    注意：会就地把碎段对应的 ``status[i]`` 改为 ``"track_only"``，并返回
    ``(kept_segments, demoted_indices)``。
    """
    n = len(status)
    runs: list[tuple[int, int]] = []
    k = 0
    while k < n:
        if status[k] == "skeleton":
            s = k
            while k < n and status[k] == "skeleton":
                k += 1
            runs.append((s, k - 1))
        else:
            k += 1

    kept: list[tuple[int, int]] = []
    demoted: list[int] = []
    for s, e in runs:
        if e - s + 1 >= min_frames:
            kept.append((s, e))
        else:
            for i in range(s, e + 1):
                status[i] = "track_only"
                demoted.append(i)
    return kept, demoted


def merge_windows(
    segs: list[tuple[int, int]],
    max_gap_frames: int,
) -> list[tuple[int, int, list[tuple[int, int]]]]:
    """间隔 <= ``max_gap_frames`` 的相邻段合并到同一个 GEM-X 推理窗口以保持时序连续。"""
    if not segs:
        return []
    groups: list[tuple[int, int, list[tuple[int, int]]]] = []
    cs, ce = segs[0]
    members = [segs[0]]
    for s, e in segs[1:]:
        if s - ce - 1 <= max_gap_frames:
            ce = e
            members.append((s, e))
        else:
            groups.append((cs, ce, members))
            cs, ce, members = s, e, [(s, e)]
    groups.append((cs, ce, members))
    return groups
