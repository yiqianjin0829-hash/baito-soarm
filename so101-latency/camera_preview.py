"""Live side-by-side preview of the recording cameras, with the same settings lerobot-record uses.

Usage (Windows, lerobot env):
    python camera_preview.py                  # wrist = index 1, top = index 2
    python camera_preview.py --cams wrist=1 top=2 --rotate wrist

Keys: G grid on/off, R rotate the first camera 180 deg, S save snapshots, Q quit.
"""
import argparse
import os
import threading
import time
import tkinter as tk
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
from PIL import Image, ImageDraw, ImageTk

WIDTH, HEIGHT, FPS = 640, 480, 30


class Feed:
    """Reads one camera in a background thread (DirectShow, MJPG), keeping only the latest frame."""

    def __init__(self, name, index):
        self.name, self.index = name, index
        self.frame, self.error = None, None
        self.times = deque(maxlen=60)
        self.lock = threading.Lock()
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self):
        cap = cv2.VideoCapture(self.index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            self.error = f"camera {self.index} did not open"
            return
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
        cap.set(cv2.CAP_PROP_FPS, FPS)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter.fourcc(*"MJPG"))
        while self.running:
            ok, frame = cap.read()
            if not ok:
                self.error = "no frame"
                time.sleep(0.05)
                continue
            self.error = None
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            with self.lock:
                self.frame = rgb
                self.times.append(time.perf_counter())
        cap.release()

    def latest(self):
        with self.lock:
            frame = None if self.frame is None else self.frame.copy()
            times = list(self.times)
        fps = (len(times) - 1) / (times[-1] - times[0]) if len(times) > 1 and times[-1] > times[0] else 0.0
        return frame, fps

    def stop(self):
        self.running = False


def parse_cams(items):
    cams = []
    for item in items:
        name, _, idx = item.partition("=")
        cams.append((name, int(idx)))
    return cams


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cams", nargs="+", default=["wrist=1", "top=2"], help="name=index pairs")
    parser.add_argument("--rotate", nargs="*", default=[], help="camera names to rotate 180 deg at start")
    parser.add_argument("--scale", type=float, default=1.0, help="display scale, e.g. 0.75 on small screens")
    parser.add_argument("--out", type=Path, default=Path("camera_snapshots"))
    args = parser.parse_args()

    feeds = [Feed(name, idx) for name, idx in parse_cams(args.cams)]
    rotate = {f.name: f.name in args.rotate for f in feeds}
    state = {"grid": True}

    root = tk.Tk()
    root.title("SO-101 camera preview  |  G grid  R rotate first cam  S save  Q quit")
    root.configure(bg="#111")
    panels = []
    for f in feeds:
        lbl = tk.Label(root, bg="#111")
        lbl.pack(side=tk.LEFT, padx=4, pady=4)
        panels.append(lbl)
    status = tk.Label(root, text="", fg="#ddd", bg="#111", anchor="w")
    status.pack(side=tk.BOTTOM, fill=tk.X)

    def render(feed, frame, fps):
        if frame is None:
            img = Image.new("RGB", (WIDTH, HEIGHT), "#222")
        else:
            img = Image.fromarray(frame)
            if rotate[feed.name]:
                img = img.rotate(180)
        draw = ImageDraw.Draw(img)
        if state["grid"]:
            w, h = img.size
            for k in (1, 2):
                draw.line([(w * k / 3, 0), (w * k / 3, h)], fill=(255, 255, 0), width=1)
                draw.line([(0, h * k / 3), (w, h * k / 3)], fill=(255, 255, 0), width=1)
        label = f"{feed.name} (index {feed.index})  {fps:4.1f} fps" + ("  rot180" if rotate[feed.name] else "")
        if feed.error:
            label += f"  [{feed.error}]"
        draw.rectangle([0, 0, 8 + 7 * len(label), 22], fill=(0, 0, 0))
        draw.text((6, 5), label, fill=(255, 255, 255))
        if args.scale != 1.0:
            img = img.resize((int(img.width * args.scale), int(img.height * args.scale)))
        return img

    def tick():
        for feed, panel in zip(feeds, panels):
            frame, fps = feed.latest()
            photo = ImageTk.PhotoImage(render(feed, frame, fps))
            panel.configure(image=photo)
            panel.image = photo
        root.after(33, tick)

    def save(_=None):
        args.out.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        saved = []
        for feed in feeds:
            frame, _ = feed.latest()
            if frame is None:
                continue
            img = Image.fromarray(frame)
            if rotate[feed.name]:
                img = img.rotate(180)
            path = args.out / f"{stamp}-{feed.name}.jpg"
            img.save(path, quality=92)
            saved.append(str(path.resolve()))
        status.configure(text="Saved: " + "   ".join(saved))

    def toggle_grid(_=None):
        state["grid"] = not state["grid"]

    def toggle_rotate(_=None):
        first = feeds[0].name
        rotate[first] = not rotate[first]

    def quit_(_=None):
        for feed in feeds:
            feed.stop()
        root.destroy()
        for feed in feeds:
            feed.thread.join(timeout=2)
        # A DirectShow read can hang on release; exit hard so the cameras are always freed.
        os._exit(0)

    for key, fn in (("g", toggle_grid), ("r", toggle_rotate), ("s", save), ("q", quit_)):
        root.bind(key, fn)
        root.bind(key.upper(), fn)
    root.protocol("WM_DELETE_WINDOW", quit_)
    status.configure(text="Opening cameras... (DirectShow can take a few seconds)")
    root.after(33, tick)
    root.mainloop()


if __name__ == "__main__":
    main()
