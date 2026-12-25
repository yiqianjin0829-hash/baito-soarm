"""Local HF Jobs launcher for SO-101. With no arguments it is strictly offline."""
from argparse import ArgumentParser
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory

from huggingface_hub import HfApi, Volume

HERE = Path(__file__).resolve().parent
DATA = Path.home()/".cache/huggingface/lerobot/local/red_blue_v7_mix"
IMAGE = "python:3.12-slim-bookworm"
GPU = "a100-large"
MINUTES = 84
MAX_COST_USD = 3.51  # 84 * $0.041667 = $3.500028
STEPS = 20000
SAVE_FREQ = 5000
BATCH = 8
LABEL = "so101-v7-position-20k"


def validate_v8(data, info):
    import csv
    import numpy as np
    with (data / "meta/v7_sources.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    labels = np.load(data / "meta/v7_target_xy.npy", mmap_mode="r")
    expected = ["red_blue_v5_fixed"] * 16 + ["red_blue_v7_supplement"] * 48 + ["red_blue_v8_supplement"] * 24
    if (info["total_episodes"] != 88 or info["fps"] != 30
            or labels.shape != (info["total_frames"], 3)
            or not np.isfinite(labels).all() or not np.isin(labels[:, 2], [0, 1]).all()
            or [r["source"] for r in rows] != expected
            or [int(r["source_episode"]) for r in rows[16:]] != [*range(48), *range(24)]
            or any(sum(r["task"] == f"Put the {c} block into the tape roll" for r in rows) != 44
                   for c in ("red", "blue"))):
        raise SystemExit("V8 数据来源、指令或位置标签异常，未打包")


def inputs(stage="v7"):
    data = DATA if stage == "v7" else DATA.with_name("red_blue_v8_mix")
    files = {p.name: p for p in [HERE/"requirements.txt", HERE/"run.sh",
                                HERE.parent/"train_v5_fixed.sh", HERE.parent/"train_v7_position.py"]}
    if not (data/"meta/info.json").is_file():
        raise SystemExit(f"请先准备训练集 {data}")
    info = json.loads((data/"meta/info.json").read_text())
    if stage == "v8":
        validate_v8(data, info)
    elif (info["total_episodes"], info["total_frames"]) != (64, 9669):
        raise SystemExit("数据集已改变，请核查 V7 标签后再打包")
    for pattern in ("data/*/*.parquet", "videos/*/*/*.mp4", "meta/episodes/*/*.parquet"):
        paths = sorted(data.glob(pattern))
        if not paths:
            raise SystemExit(f"缺少 {pattern}")
        for p in paths:
            files[str(p.relative_to(data.parent))] = p
    for name in ("info.json", "tasks.parquet", "stats.json", "v7_target_xy.npy", "v7_cuts.csv",
                 "v7_position_audit.csv", "v7_sources.csv"):
        files[f"{data.name}/meta/{name}"] = data/"meta"/name
    manifest = ""
    for dest, p in files.items():
        if p.is_symlink() or not p.is_file():
            raise SystemExit(f"检查文件 {p}")
        digest = sha256()
        with p.open("rb") as f:
            for chunk in iter(lambda: f.read(2**20), b""):
                digest.update(chunk)
        manifest += f"{digest.hexdigest()}  {dest}\n"
    return files, manifest, sha256(manifest.encode()).hexdigest()[:16]


def launch_script(version, stage="v7"):
    # Reuse the immutable upload. Apply run-specific settings only to the
    # verified scratch copy, before both the smoke test and the full run.
    script = (HERE / "run.sh").read_text()
    check = "sha256sum -c manifest.sha256"
    if script.count(check) != 1 or not re.fullmatch("[0-9a-f]{16}", version):
        raise ValueError("Unexpected V7 bootstrap or version")
    if stage == "v8":
        # Keep the original uploaded V7 files unchanged. Only change the verified
        # job-local dataset and output names. Both runs use the same trainer.
        move = 'mv red_blue_v7_mix '
        if script.count(move) != 1:
            raise ValueError("Unexpected dataset path in bootstrap")
        script = script.replace(move, """sed -i 's/red_blue_v7_mix/red_blue_v8_mix/g; s/smolvla_red_blue_v7_position/smolvla_red_blue_v8_position/g' train_v5_fixed.sh
grep -Fx '    repo=local/red_blue_v8_mix' train_v5_fixed.sh
grep -Fx '    name=smolvla_red_blue_v8_position' train_v5_fixed.sh
mv red_blue_v8_mix """)
    return script.replace(check, f"""[[ "$(sha256sum manifest.sha256 | cut -c1-16)" == "{version}" ]]
{check}
sed -i 's/^    steps=15000$/    steps={STEPS}/; s/^    save_freq=2500$/    save_freq={SAVE_FREQ}/; s/^    batch=8$/    batch={BATCH}/' train_v5_fixed.sh
grep -Fx '    steps=2' train_v5_fixed.sh
grep -Fx '    steps={STEPS}' train_v5_fixed.sh
grep -Fx '    save_freq={SAVE_FREQ}' train_v5_fixed.sh
grep -Fx '    batch={BATCH}' train_v5_fixed.sh""")


def job_args(namespace, bucket, version, stage="v7"):
    run = "train-" + datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
    return dict(image=IMAGE, command=["bash", "-c", launch_script(version, stage), "run.sh", "train"],
                volumes=[Volume(type="bucket", source=bucket, mount_path="/store", read_only=False)],
                env={"V7_INPUT": version, "V7_RUN": run}, flavor=GPU, timeout=f"{MINUTES}m",
                labels={"experiment": LABEL.replace("v7", stage)},
                name=f"so101-{stage}-{run}", namespace=namespace, attempts=1)


def check_budget(api, ns, stage="v7"):
    hw = next(h for h in api.list_jobs_hardware() if h.name == GPU)
    if hw.unit_label != "minute" or not hw.unit_cost_micro_usd:
        raise SystemExit("无法核实 GPU 分钟费率，未提交")
    projected = hw.unit_cost_micro_usd * MINUTES / 1_000_000
    if projected > MAX_COST_USD:
        raise SystemExit("GPU 预计费用超出本次限额，未提交")
    for label in ((LABEL, "so101-v7-position-15k") if stage == "v7" else (LABEL.replace("v7", stage),)):
        if next(iter(api.list_jobs(namespace=ns, labels={"experiment": label})), None) is not None:
            raise SystemExit("同一空间已有本次实验的任务，避免重复计费，请先检查任务状态和剩余预算。")
    return projected


def main():
    parser = ArgumentParser()
    parser.add_argument("mode", nargs="?", choices=["plan","upload","train"], default="plan")
    parser.add_argument("namespace", nargs="?")
    parser.add_argument("--v8", action="store_true")
    args = parser.parse_args()
    stage = "v8" if args.v8 else "v7"
    files, manifest, version = inputs(stage)
    print(f"{stage.upper()} {version} · {len(files)} 个文件 · {sum(f.stat().st_size for f in files.values())/2**20:.1f} MiB")
    print("含两路原始 MP4（含训练区间外的帧）、动作、位置标签、元数据和训练代码。")
    if args.mode == "plan":
        print(f"仅本地预览，没有上传或提交。{GPU} 合计最长 {MINUTES} 分钟，目标 {STEPS} 步，batch {BATCH}，每 {SAVE_FREQ} 步保存。")
        print(*files, sep="\n")
        return
    ns = args.namespace
    if not ns or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9-]*", ns):
        parser.error("请明确填写 HF 组织或账号的英文 ID")
    api = HfApi(token=True)
    me = api.whoami()
    if ns not in [me["name"], *(o["name"] for o in me.get("orgs", []))]:
        raise SystemExit("该 ID 不属于当前账号或所在组织，请检查 hf auth whoami")
    bucket = f"{ns}/so101-{stage}-{version}"
    print(f"当前账号 {me['name']}，存储与计费空间 {ns}，私有桶 {bucket}")
    if args.mode == "upload":
        if input("确认公司允许上传以上数据，输入 UPLOAD 继续：").strip() != "UPLOAD":
            raise SystemExit("取消上传")
        api.create_bucket(bucket, private=True, exist_ok=True)
    if not api.bucket_info(bucket).private:
        raise SystemExit("存储桶不是私有，停止操作")
    prefix = f"inputs/{version}"
    if args.mode == "upload":
        with TemporaryDirectory() as d:
            for dest, src in files.items():
                out = Path(d)/dest
                out.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, out)
            (Path(d)/"manifest.sha256").write_text(manifest)
            api.sync_bucket(d, f"hf://buckets/{bucket}/{prefix}")
        print("上传完成，未提交 GPU 任务。")
        return
    paths = {entry.path: getattr(entry,"size",None) for entry in api.list_bucket_tree(bucket,recursive=True)}
    expected = {f"{prefix}/{k}": f.stat().st_size for k,f in files.items()}
    expected[f"{prefix}/manifest.sha256"] = len(manifest.encode())
    if any(paths.get(k) != v for k,v in expected.items()):
        raise SystemExit("输入缺失或大小不符，请先完成 upload")
    projected = check_budget(api, ns, stage)
    opts = job_args(ns, bucket, version, stage)
    print(f"付费 GPU {GPU} · 试跑通过后自动训练 {STEPS} 步 · batch {BATCH} · 每 {SAVE_FREQ} 步保存 · 合计最长 {MINUTES} 分钟，预计算力费约 ${projected:.2f} · 输出 runs/{opts['env']['V7_RUN']}")
    if input(f"确认计费空间和费用，输入 {args.mode.upper()} 提交：").strip() != args.mode.upper():
        raise SystemExit("已取消，未提交")
    job = api.run_job(**opts)
    print(job.url)
    print(f"hf jobs logs --follow --namespace {ns} {job.id}")


if __name__ == "__main__":
    main()
