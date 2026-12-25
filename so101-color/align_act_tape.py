"""Compare the ACT V2 reference with the live C920. No robot, recording or inference."""
from pathlib import Path
import tkinter as tk

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageTk

from rollout_color import TOP

REFERENCE = Path(__file__).with_name("results") / "act_v2_top_ep28.png"
TAPE = (123, 294, 119, 114)
CORNER = (410, 259, 70, 72)


def offset(ref, live, region, threshold):
    """Translation in native camera pixels, or None when the patch isn't recognizable."""
    x, y, w, h = region
    r = 40
    scores = cv2.matchTemplate(live[y-r:y+h+r, x-r:x+w+r], ref[y:y+h, x:x+w],
                               cv2.TM_CCOEFF_NORMED)
    _, score, _, (u, v) = cv2.minMaxLoc(scores)
    if score < threshold or max(abs(u-r), abs(v-r)) >= r:
        return None
    return u-r, v-r


def correction(ref, live, anchor):
    shift = offset(ref, live, CORNER, 0.88) if anchor else (0, 0)
    if shift is None:
        return None, "看不清桌角，请移开遮挡或取消桌角对齐"
    tape = offset(ref, live, TAPE, 0.80)
    if tape is None:
        return shift, "请把胶带放在白圈附近，移开手后再看提示"
    dx, dy = shift[0] - tape[0], shift[1] - tape[1]
    moves = [f"向{'右' if dx > 0 else '左'} {abs(dx)} px" if abs(dx) > 2 else "",
             f"向{'下' if dy > 0 else '上'} {abs(dy)} px" if abs(dy) > 2 else ""]
    message = "胶带按画面方向移动    " + "    ".join(moves).strip() if any(moves) else "胶带已对齐（两轴偏差均在 2 px 内）"
    return shift, message


def caption(widget, text, size, color):
    # This conda build of Tk only has X11 bitmap fonts, missing many Chinese glyphs.
    if getattr(widget, "caption", None) == text:
        return
    widget.caption = text
    try:
        font = ImageFont.truetype("NotoSansCJK-Regular.ttc", size, index=2)
    except OSError:
        widget.configure(text=text, fg=color)
        return
    icon = Image.new("RGBA", (round(font.getlength(text))+8, size+12))
    ImageDraw.Draw(icon).text((4, icon.height//2), text, fill=color, font=font, anchor="lm")
    widget.icon = ImageTk.PhotoImage(icon)
    widget.configure(image=widget.icon)


def main():
    ref = cv2.imread(str(REFERENCE))
    if ref is None or ref.shape != (480, 640, 3):
        raise RuntimeError(f"缺少 640×480 训练参考图 {REFERENCE}")
    gray = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY)
    cap = cv2.VideoCapture(TOP, cv2.CAP_V4L2)
    try:
        if not cap.isOpened():
            raise RuntimeError("无法打开 C920，请先退出占用顶视相机的程序。")
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        win = tk.Tk()
        win.title("ACT V2  ·  胶带位置对照  |  仅顶视相机")
        bg, fg, accent = "#131c29", "#f1f5f9", "#68ead4"
        win.configure(bg=bg)
        width = int(min(960, (win.winfo_screenwidth()-60)/2, (win.winfo_screenheight()-260)*4/3))
        width -= width % 4
        height = width*3//4
        def label(text, color=fg):
            widget = tk.Label(win, bg=bg)
            caption(widget, text, 23, color)
            return widget
        def photo(bgr):
            return ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).resize((width, height), Image.Resampling.BILINEAR))

        label("ACT V2    训练画面   ·   示教 28").grid(row=0, column=0, pady=10)
        title = label("C920    实时画面", accent)
        title.grid(row=0, column=1)
        left, right = [tk.Canvas(win, width=width, height=height, highlightthickness=0) for _ in range(2)]
        for col, canvas in enumerate((left, right)):
            canvas.grid(row=1, column=col, padx=6)
        original = photo(ref)
        left.create_image(0, 0, image=original, anchor="nw")
        live = right.create_image(0, 0, anchor="nw")
        guide = right.create_oval(0, 0, 0, 0, outline="white", width=2, dash=(7, 4))
        status = label("正在读取顶视相机…", accent)
        status.grid(row=2, columnspan=2, pady=8)
        bar = tk.Frame(win, bg=bg)
        bar.grid(row=3, columnspan=2, pady=(0, 12))
        anchor = tk.BooleanVar(value=True)
        overlay = tk.BooleanVar(value=False)
        for text, var in (("按桌角对齐", anchor), ("叠加训练画面（空格）", overlay)):
            toggle = tk.Checkbutton(bar, variable=var, bg=bg, fg=fg, activebackground=bg,
                                    activeforeground=fg, selectcolor=bg, takefocus=False)
            caption(toggle, text, 19, fg)
            toggle.pack(side="left", padx=12)
        close = tk.Button(bar, command=win.quit, takefocus=False)
        caption(close, "退出并释放相机（Esc）", 18, bg)
        close.pack(side="left", padx=15)
        win.bind("<space>", lambda e: overlay.set(not overlay.get()))
        for key in ("<Escape>", "q", "Q"):
            win.bind(key, lambda e: win.quit())
        win.protocol("WM_DELETE_WINDOW", win.quit)
        win.eval("tk::PlaceWindow . center")
        win.lift()
        win.after(100, win.focus_force)

        def refresh():
            ok, frame = cap.read()
            if not ok or frame.shape != ref.shape:
                caption(status, "顶视相机读取失败，请关闭窗口并检查相机。", 23, accent)
                right.delete("all")
                cap.release()
                return
            shift, message = correction(gray, cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), anchor.get())
            caption(status, message, 23, accent)
            blend = overlay.get() and shift is not None
            caption(title, "C920    实时 + 训练叠加" if blend else "C920    实时画面   ·   白圈对准胶带上沿", 23, accent)
            if shift is not None:
                x, y = shift
                right.coords(guide, *[(v+d)*width/640 for v, d in zip((135, 302, 230, 380), (x, y, x, y))])
                if blend:
                    aligned = cv2.warpAffine(ref, np.float32([[1, 0, x], [0, 1, y]]),
                                             (640, 480), dst=frame.copy(), borderMode=cv2.BORDER_TRANSPARENT)
                    frame = cv2.addWeighted(frame, 0.55, aligned, 0.45, 0)
            right.itemconfigure(guide, state="normal" if shift is not None else "hidden")
            right.photo = photo(frame)
            right.itemconfigure(live, image=right.photo)
            win.after(30, refresh)

        refresh()
        win.mainloop()
        win.destroy()
    finally:
        cap.release()


if __name__ == "__main__":
    main()
