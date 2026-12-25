"""Fixed-position red/blue test for SmolVLA. The placement overlay is display-only."""
import csv
from functools import lru_cache
import time
from pathlib import Path

PLAN = Path(__file__).with_name("results") / "color_position_test.csv"
COLORS = {"r": "红", "b": "蓝"}
LABELS = ("首次靠近(红/蓝/中间)", "首次夹住(红/蓝/空)", "实际放入(红/蓝/无)")


@lru_cache(maxsize=4)
def _guide_font(size):
    from PIL import ImageFont
    return ImageFont.truetype("NotoSansCJK-Regular.ttc", size, index=2)


def _guide_text(widget, text, size=17, color="#142435"):
    """Tk's bitmap fonts sometimes render Chinese instructions as empty squares."""
    from PIL import Image, ImageDraw, ImageTk
    if getattr(widget, "last_text", None) == (text, color):
        return
    widget.last_text = (text, color)
    try:
        font = _guide_font(size)
    except OSError:
        widget.configure(text=text, fg=color)
        return
    icon = Image.new("RGBA", (round(font.getlength(text))+10, size+12))
    ImageDraw.Draw(icon).text((5, icon.height//2), text, font=font, fill=color, anchor="lm")
    widget.caption_image = ImageTk.PhotoImage(icon, master=widget)
    widget.configure(image=widget.caption_image)


def read_plan(*, v5_fixed=False):
    with PLAN.open(encoding="utf-8-sig", newline="") as f:
        plan = list(csv.DictReader(f))
    for i, row in enumerate(plan, 1):
        if (row["轮次"] != str(i) or {row["A点颜色"], row["B点颜色"]} != {"红", "蓝"}
                or row[row["目标点"] + "点颜色"] != COLORS[row["指令"]]):
            raise ValueError(f"测试表第 {i} 轮颜色或目标不一致")
    if v5_fixed:
        from v5_guide import POINTS
        plan = [row for row in plan if row["位置组"] == "1"]
        if (len(plan) != 4 or len({(r["A点颜色"], r["指令"]) for r in plan}) != 4
                or any((int(r[p+"点x"]), int(r[p+"点y"])) != POINTS[p] for p in "AB" for r in plan)):
            raise ValueError("V5 测试表与示教点位不一致")
    return plan


def describe(row):
    a, b = (f"{p} 放{row[p+'点颜色']} ({row[p+'点x']}, {row[p+'点y']})" for p in "AB")
    return (f"第 {row['轮次']} 轮 · 第 {row['位置组']} 组 · {row['布置重点']}   "
            f"{a}   {b}   搬{COLORS[row['指令']]}块（{row['目标点']}）")


def preview(robot, row, *, heading=None, hint=None, measure=None, reset_step=None,
            done_text="摆放完成，回到终端确认", circles_only=False):
    from tkinter import Tk, Label, Button, Canvas
    from PIL import Image, ImageTk

    win = Tk()
    win.title("SO-101  ·  复位与摆放（不录制）" if reset_step else "SO-101  ·  红蓝方块摆放")
    guided = "布局" in row
    if guided:
        label = row.get("阶段", "V7")
        total = row.get("总数", 48)
        win.title(f"SO-101  ·  {label}  {row['轮次']}/{total}  ·  预览中，未录制")
        win.lift()
    ready = following = False

    def confirm():
        nonlocal ready
        if not following:
            ready = True

    try:
        title = Label(win, text=heading or describe(row), font=("sans", 13))
        if guided:
            _guide_text(title, title["text"])
        title.pack(padx=10, pady=8)
        canvas = Canvas(win, width=640, height=480, highlightthickness=0)
        canvas.pack()
        background = canvas.create_image(0, 0, anchor="nw")
        points = () if not row or (guided and measure is None) else ("A", "B")
        for p in points:
            x, y = int(row[p+"点x"]), int(row[p+"点y"])
            if circles_only:
                canvas.create_oval(x-22, y-22, x+22, y+22, outline="white", width=3)
                continue
            color = "#ff4949" if row[p+"点颜色"] == "红" else "#318aff"
            for outline, width in [("white", 6), (color, 3)]:
                canvas.create_oval(x-22, y-22, x+22, y+22, outline=outline, width=width)
            if guided:
                for outline, width in [("white", 3), (color, 1)]:
                    canvas.create_line(x-6, y, x+6, y, fill=outline, width=width)
                    canvas.create_line(x, y-6, x, y+6, fill=outline, width=width)
            canvas.create_rectangle(x-10, y-45, x+10, y-24, fill=color, outline="white")
            canvas.create_text(x, y-35, text=p, fill="white", font=("sans", 12, "bold"))
        if measure:
            status = Label(win, font=("sans", 14 if guided else 12))
            status.pack(pady=3)
        tip = Label(win, text=hint or "对齐方块中心。请保持胶带卷位置不变。关闭窗口退出测试。")
        if guided:
            _guide_text(tip, tip["text"], 15)
        tip.pack(pady=5)
        done = Button(win, text=done_text, command=confirm)
        if guided:
            _guide_text(done, done_text)
        if circles_only:
            win.bind("<space>", lambda event: confirm())
        if reset_step:
            def set_following(active):
                nonlocal following
                following = active
                toggle.configure(text="暂停跟随（→）" if active else "开始回位跟随",
                                 fg="#b54708" if active else "#164f86")
                if guided:
                    _guide_text(toggle, toggle["text"], 17, toggle["fg"])
                done.configure(state="disabled" if active else "normal")

            toggle = Button(win, command=lambda: set_following(not following))
            toggle.pack(pady=3)
            set_following(False)
            win.bind("<Right>", lambda event: set_following(False))
        done.pack(pady=6)
        # Pump Tk on the main thread so camera errors propagate before any trial starts.
        closed = False

        def cancel():
            nonlocal closed
            closed = True

        win.protocol("WM_DELETE_WINDOW", cancel)
        while True:
            tick = time.monotonic()
            win.update()
            if ready or closed:
                break
            frame = robot.get_observation()["top"]
            if frame.shape[:2] != (480, 640):
                raise ValueError(f"俯视图分辨率不匹配 {frame.shape}")
            if following:
                reset_step()
            if measure:
                message, aligned = measure(frame, row)
                fg = "#17713a" if aligned else "#b54708"
                if guided:
                    _guide_text(status, message, 18, fg)
                else:
                    status.configure(text=message, fg=fg)
            photo = ImageTk.PhotoImage(Image.fromarray(frame), master=win)
            canvas.itemconfigure(background, image=photo)
            period = 1 / 30 if following else 0.07
            time.sleep(max(0, tick + period - time.monotonic()))
        return ready
    finally:
        win.destroy()


class PositionTest:
    def __init__(self, directory, policy_path, show_preview=True, *, v5_fixed=False):
        self.plan = read_plan(v5_fixed=v5_fixed)
        self.v5_fixed = v5_fixed
        self.file = Path(directory) / "color_position_results.csv"
        self.policy = str(Path(policy_path).resolve())
        self.show_preview = show_preview
        self.index = 0
        if self.file.exists():
            with self.file.open(encoding="utf-8-sig", newline="") as f:
                for row in csv.DictReader(f):
                    expected = self.plan[self.index]
                    if (row["policy"] != self.policy or any(row[k] != v for k, v in expected.items()
                            if k not in (*LABELS, "结果(y/n/w)", "备注"))):
                        raise ValueError("现有记录与模型或测试表不一致，请用 --output 指定另一目录")
                    self.index += 1
        print(f"红蓝对照测试已记录 {self.index}/{len(self.plan)} 轮，结果保存在 {self.file}")

    @property
    def done(self):
        return self.index == len(self.plan)

    def pick(self, robot):
        if self.done:
            print("全部测试已完成。")
            return None
        row = self.plan[self.index]
        print("\n" + describe(row))
        if self.show_preview:
            if self.v5_fixed:
                from v5_guide import measure
                placement = dict(row)
                for p in "AB":
                    for axis in "xy":
                        key = p + "点" + axis
                        placement[key] = int(row[key])
                if not preview(robot, placement, measure=measure):
                    return None
            elif not preview(robot, row):
                return None
        while True:
            answer = input("手离开工作区并确认路径清空，回车开始本轮，q 退出 ").strip().lower()
            if answer == "q":
                return None
            if not answer:
                return {"r": "red", "b": "blue"}[row["指令"]]

    def record(self, stamp, *, returned=False):
        row = self.plan[self.index].copy()
        print("按顺序输入三个字符：首次靠近、首次闭合夹住、最终放入胶带卷。")
        print("r 红，b 蓝，n 中间或空或无，? 看不清。例：rnr 表示靠近红、首次夹空、最终放入红。")
        while True:
            prompt = "已回位，请评分 " if returned else "确认夹爪空置且回位路径已清空，提交后回位 "
            s = input(prompt).strip().lower().replace(" ", "")
            if len(s) == 3 and all(c in "rbn?" for c in s):
                break
            print("请输入 3 个字符，每个只能是 r、b、n 或 ?。")
        for key, value, empty in zip(LABELS, s, ("中间", "空", "无")):
            row[key] = COLORS.get(value, empty if value == "n" else "?")
        result = {"n": "n", "?": "?"}.get(s[2], "y" if s[2] == row["指令"] else "w")
        row.update({"结果(y/n/w)": result, "time": stamp, "policy": self.policy})
        with self.file.open("a", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(row))
            if f.tell() == 0:
                writer.writeheader()
            writer.writerow(row)
        self.index += 1
        print(f"已记录 {self.index}/{len(self.plan)}，本轮结果 {result}")
        return result
