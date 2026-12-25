"""Guided V5 and V7 layouts in original 640 x 480 top-camera coordinates."""
import csv
from pathlib import Path

import cv2
import numpy as np

from position_test import COLORS, preview

POINTS = {"A": (311, 326), "B": (348, 254)}
STAGES = {"fixed": 12, "shift": 4, "recovery": 4, "v7": 12, "v8": 6}
V7_PLAN = Path(__file__).with_name("results") / "smolvla_v7_supplement48.csv"
V8_PLAN = V7_PLAN.parent / "v7_020000_audit" / "pilot24.csv"
DIRECTIONS = ("偏近", "偏远", "偏左", "偏右")
OFFSETS = ((-8, 0), (0, 8), (8, 0), (0, -8))


def supplement(path=V7_PLAN, stage="v7"):
    rows = []
    total = 4 * STAGES[stage]
    with path.open(encoding="utf-8-sig", newline="") as source:
        for i, entry in enumerate(csv.DictReader(source), 1):
            row = {"轮次": int(entry["序号"]), "布局": int(entry["布局"]),
                   "指令": {"红": "r", "蓝": "b"}[entry["指令"]],
                   "目标点": entry["目标点"], "纠偏起点": ""}
            for p in POINTS:
                row[p+"点颜色"] = entry[p+"点颜色"]
                for axis in "xy":
                    row[p+"点"+axis] = int(entry[p+"点"+axis])
            if (row["轮次"] != i or row["布局"] != (i-1)//4+1
                    or {row["A点颜色"], row["B点颜色"]} != {"红", "蓝"}
                    or row[row["目标点"]+"点颜色"] != entry["指令"]):
                raise ValueError(f"{stage.upper()} 第 {i} 条示教与颜色或布局不匹配")
            if stage == "v8":
                row.update(阶段="V8", 总数=total)
            rows.append(row)
    if len(rows) != total:
        raise ValueError(f"{stage.upper()} 补录表应有 {total} 条")
    for start in range(0, total, 4):
        group = rows[start:start+4]
        if (len({(r["A点颜色"], r["指令"]) for r in group}) != 4
                or len({tuple(r[p+"点"+k] for p in POINTS for k in "xy") for r in group}) != 1):
            raise ValueError(f"检查 {stage.upper()} 布局 {group[0]['布局']} 的坐标和换色顺序")
    return rows


def plan(stage):
    """Each consecutive pair shares a layout. Rotate both target and colour order."""
    if stage == "v7":
        return supplement()
    if stage == "v8":
        return supplement(V8_PLAN, stage)
    rows = []
    for cycle in range(STAGES[stage]):
        dx, dy = OFFSETS[cycle] if stage == "shift" else (0, 0)
        for pair in range(2):
            a_red = (cycle + pair) % 2 == 0
            red_first = (cycle // 2 + pair) % 2 == 0
            for red in (red_first, not red_first):
                row = {"轮次": len(rows) + 1, "指令": "r" if red else "b",
                       "目标点": "A" if a_red == red else "B",
                       "纠偏起点": DIRECTIONS[cycle] if stage == "recovery" else ""}
                for p, (x, y) in POINTS.items():
                    row[p+"点x"], row[p+"点y"] = x + dx, y + dy
                    row[p+"点颜色"] = "红" if (p == "A") == a_red else "蓝"
                rows.append(row)
    return rows


def describe(row):
    spots = "   ".join(f"{p} 放{row[p+'点颜色']} ({row[p+'点x']}, {row[p+'点y']})" for p in POINTS)
    extra = f" · 从{row['纠偏起点']}处纠偏" if row["纠偏起点"] else ""
    if "布局" in row:
        change = ("新布局", "原位复原", "红蓝换位", "原位复原")[(row["轮次"]-1) % 4]
        total = row.get("总数", 48)
        return (f"{row.get('阶段', 'V7')}  {row['轮次']}/{total}  ·  布局 {row['布局']}/{total//4}  ·  {change}   "
                f"{spots}   本次搬{COLORS[row['指令']]}块（{row['目标点']}）")
    return f"第 {row['轮次']} 条   {spots}   搬{COLORS[row['指令']]}块（{row['目标点']}）{extra}"


def measure(frame, row):
    """Advisory only. Work on an RGB crop, never draw on the observation."""
    x0, y0 = 235, 180
    h, s, v = cv2.split(cv2.cvtColor(frame[y0:405, x0:430], cv2.COLOR_RGB2HSV))
    masks = {"红": ((h < 10) | (h > 170)) & (s > 112) & (v > 45),
             "蓝": (h > 98) & (h < 140) & (s > 92) & (v > 28)}
    good, hints = True, []
    for p in POINTS:
        color = row[p+"点颜色"]
        _, _, stats, centers = cv2.connectedComponentsWithStats(masks[color].astype("uint8"))
        candidates = np.flatnonzero((stats[:, 4] >= 250) & (stats[:, 4] <= 2300))
        candidates = candidates[candidates != 0]
        if not len(candidates):
            hints.append(f"{p} {color}块未识别，请目视核对")
            good = False
            continue
        x, y = centers[max(candidates, key=lambda i: stats[i, 4])]
        dx, dy = round(row[p+"点x"] - x0 - x), round(row[p+"点y"] - y0 - y)
        directions = []
        if abs(dx) > 5:
            directions.append(f"{'右' if dx > 0 else '左'}移 {abs(dx)}")
        if abs(dy) > 5:
            directions.append(f"{'下' if dy > 0 else '上'}移 {abs(dy)}")
        good &= not directions
        hints.append(f"{p} {color}块 " + (" ".join(directions) + " px" if directions else "已对齐"))
    return "     ".join(hints), good


def guide(robot, row, *, reset_step=None, finished=False):
    if reset_step is None:
        return preview(robot, row, heading=describe(row), measure=measure,
                       hint="按画面方向微调，保持胶带卷和方块朝向不变。提示仅供参考，请目视确认。关窗退出。")
    return preview(robot, row, heading="本次录制结束 · 可手动回位，无需摆块" if finished else describe(row),
                   reset_step=reset_step, measure=None if finished else measure,
                   hint="当前不录制。清空工作区后再开启跟随，用主臂回位。按 → 或点击暂停后再摆块。",
                   done_text="复位完成，结束本次录制" if finished else "摆放完成，回到终端确认")
