"""V7 fixed vs recombined pairs, using the same camera frame and home as the V7 rollout."""
from collections import Counter
import csv
from pathlib import Path

import cv2
import numpy as np

from position_test import COLORS, preview
from v5_guide import measure

PLAN = Path(__file__).with_name("results") / "v8_research" / "pairing_test16.csv"
HOLDOUT = PLAN.parent.parent / "smolvla_v7_holdout16.csv"
STAGES = ("首次接近", "首次夹住", "稳定抬起", "最终放入")
KEYS = ("轮次", "布局", "类型", "A点x", "A点y", "A点颜色", "B点x", "B点y", "B点颜色", "指令", "目标点")


def read_pairs(*, holdout=False):
    with (HOLDOUT if holdout else PLAN).open(encoding="utf-8-sig", newline="") as f:
        rows = []
        for r in csv.DictReader(f):
            if holdout:
                r.update(轮次=r["序号"], 类型="留出布局")
            rows.append({k: r[k] for k in KEYS})
    combos = Counter()
    layouts = {}
    for i, r in enumerate(rows, 1):
        for k in ("轮次", "布局", "A点x", "A点y", "B点x", "B点y"):
            r[k] = int(r[k])
        if (r["轮次"] != i or r["目标点"] not in ("A", "B")
                or {r["A点颜色"], r["B点颜色"]} != {"红", "蓝"}
                or r[r["目标点"] + "点颜色"] != r["指令"]):
            raise ValueError(f"检查第 {i} 轮颜色和目标")
        layout = (r["类型"], r["A点x"], r["A点y"], r["B点x"], r["B点y"])
        if layouts.setdefault(r["布局"], layout) != layout:
            raise ValueError("同一布局的坐标或类型发生变化")
        combos[(r["布局"], r["A点颜色"], r["指令"])] += 1
        r.update(阶段="留出位置测试" if holdout else "配对测试", 总数=16)
    expected = {"留出布局": 16} if holdout else {"原配对": 8, "新配对": 8}
    if (len(rows) != 16 or len(layouts) != 4 or len(combos) != 16
            or Counter(r["类型"] for r in rows) != expected):
        raise ValueError("配对表应为四组各四轮")
    return rows


def describe(r):
    return (f"第 {r['轮次']}/16 轮   A 放{r['A点颜色']} ({r['A点x']}, {r['A点y']})   "
            f"B 放{r['B点颜色']} ({r['B点x']}, {r['B点y']})   搬{r['指令']}块（{r['目标点']}）")


def wrist_pixels(rgb, color):
    h, s, v = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV))
    mask = (((h < 10) | (h > 170)) & (s > 112) & (v > 45) if color == "红"
            else (h > 98) & (h < 140) & (s > 92) & (v > 28))
    return int(mask.sum())


def show(robot, row):
    return preview(robot, row, heading=describe(row), measure=measure,
                   hint="照画面方向调整。请保持胶带圈和方块朝向不变，手离开工作区后再确认。关窗退出。")


def near_v8_target(row):
    # This planned location is 3.7 px from a V8 target, within placement tolerance.
    p = row["目标点"]
    return (int(row[p+"点x"]), int(row[p+"点y"])) == (310, 250)


class PairingTest:
    def __init__(self, directory, policy_path, *, holdout=False):
        self.plan = read_pairs(holdout=holdout)
        self.holdout = holdout
        self.file = Path(directory) / ("holdout_results.csv" if holdout else "pairing_results.csv")
        self.policy = str(Path(policy_path).resolve())
        self.scores = []
        if self.file.exists():
            with self.file.open(encoding="utf-8-sig", newline="") as f:
                for saved in csv.DictReader(f):
                    if (self.done or saved["policy"] != self.policy
                            or any(saved[k] != str(self.plan[self.index][k]) for k in KEYS)
                            or not all(saved.get(k) for k in (*STAGES, "结果", "time"))):
                        raise ValueError(f"模型、计划或评分不匹配，请检查 {self.file}")
                    self.scores.append(saved)
        print(f"{self.plan[0]['阶段']}已记录 {self.index}/16 轮，结果保存在 {self.file}")

    @property
    def index(self):
        return len(self.scores)

    @property
    def done(self):
        return self.index == len(self.plan)

    def summary(self):
        if self.holdout:
            groups = [("全部留出布局", self.scores),
                      ("排除接近 V8 示教点的第 6、8 轮", [r for r in self.scores if not near_v8_target(r)])]
        else:
            groups = [(name, [r for r in self.scores if r["类型"] == name]) for name in ("原配对", "新配对")]
        for group, rows in groups:
            if rows:
                parts = []
                for k in STAGES:
                    known = [r for r in rows if r[k] != "?"]
                    result = f"{sum(r[k] == r['指令'] for r in known)}/{len(known)}" if known else "未评分"
                    parts.append(f"{k} {result}")
                print(group, f"共 {len(rows)} 轮", "  ".join(parts), "（只统计已评分项）")

    def pick(self, robot):
        if self.done:
            self.summary()
            return None
        row = self.plan[self.index]
        print(describe(row))
        while show(robot, row):
            answer = input("确认手已离开、路径清空，回车执行本轮，p 重新预览，q 退出 ").strip().lower()
            if answer == "q":
                return None
            if not answer:
                return "red" if row["指令"] == "红" else "blue"
        return None

    def record(self, stamp, *, returned, first, reason):
        r = self.plan[self.index]
        print(f"第 {self.index+1} 轮，指令搬{r['指令']}。依次输入 接近、首次夹住、稳定抬起、最终放入。")
        print("r 红，b 蓝，n 偏离或空，? 看不清。例如 rrrr 全程红，bnnn 靠近蓝但抓空。")
        print("也可只报最终结果 y 成功、n 失败、w 搬错，前三项将标为 ?。")
        while True:
            prompt = "已回位，输入评分 " if returned else "确认夹爪空置、路径清空，提交评分后回位 "
            s = input(prompt).strip().lower().replace(" ", "")
            goal = "r" if r["指令"] == "红" else "b"
            if s in ("y", "n", "w"):
                s = "???" + {"y": goal, "n": "n", "w": "b" if goal == "r" else "r"}[s]
            if len(s) == 4 and all(c in "rbn?" for c in s):
                break
            print("请输入四项评分或单个 y、n、w。")
        result = {"n": "n", "?": "?"}.get(s[-1], "y" if s[-1] == goal else "w")
        row = {key: r[key] for key in KEYS}
        for key, val, empty in zip(STAGES, s, ("偏离", "空", "空", "无")):
            row[key] = COLORS.get(val, empty if val == "n" else "?")
        row.update(腕部首帧目标色像素=wrist_pixels(first["wrist"], r["指令"]),
                   摆放检查=measure(first["top"], r)[0], 结果=result, 停止原因=reason,
                   time=stamp, policy=self.policy)
        with self.file.open("a", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(row))
            if f.tell() == 0:
                writer.writeheader()
            writer.writerow(row)
        self.scores.append(row)
        print(f"已保存 {self.index}/16 轮，结果 {result}")
        return result


def preview_only(test, config):
    from lerobot.cameras.opencv import OpenCVCamera
    camera = OpenCVCamera(config)

    class View:
        def get_observation(self):
            return {"top": camera.read_latest()}

    camera.connect()
    try:
        show(View(), test.plan[test.index])
    finally:
        camera.disconnect()
