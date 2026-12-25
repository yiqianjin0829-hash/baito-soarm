"""Build the V8 mixed dataset offline. Preserve V7 label names for the same trainer."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

os.environ["HF_HUB_OFFLINE"] = "1"

from prepare_v7 import BASE, NEW, SOURCE, build, load_source, selected_ids
from v7_positions import make_labels

EXTRA = BASE / "red_blue_v8_supplement"
DEST = BASE / "red_blue_v8_mix"


def main():
    if DEST.exists():
        raise SystemExit(f"已有 V8 训练副本，未覆盖 {DEST}")
    info = EXTRA / "meta/info.json"
    count = json.loads(info.read_text())["total_episodes"] if info.exists() else 0
    if count != 24:
        raise SystemExit(f"V8 已补录 {count}/24 条。请完成录制并正常退出后再合并。")
    sources = [load_source(SOURCE, "fixed", selected_ids()),
               load_source(NEW, "v7", range(48)),
               load_source(EXTRA, "v8", range(24))]
    with TemporaryDirectory(dir=BASE) as tmp:
        out = Path(tmp) / DEST.name
        build(out, sources)
        make_labels(out, include_v8=True)
        out.rename(DEST)
    print(f"V8 数据和位置标签已核对并保存至 {DEST}。未启动训练。")


if __name__ == "__main__":
    main()
