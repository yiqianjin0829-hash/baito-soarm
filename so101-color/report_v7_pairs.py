"""Render an offline trial-by-trial comparison beside the pairing results."""
import base64
from pathlib import Path
import math
import pandas as pd

RUN = Path(__file__).resolve().parent / "results_rollout/v7_020000_pairs"


def table(rows, col):
    html = ""
    for key, g in rows.groupby(col, sort=True):
        rates = []
        for _, p in g.groupby('类型', sort=True):
            rates.append(f'{(p["结果"]=="y").sum()}/{len(p)}')
        assert len(rates) == 2
        html += f'<tr><td>{key}</td><td>{rates[0]}</td><td>{rates[1]}</td><td>{g["距实际目标px"].median():.1f}</td></tr>'
    return html


def trial(r, folder=RUN):
    i = r['轮次']
    tag = f'{r["time"]}-{"red" if r["指令"] == "红" else "blue"}-trial{i}'
    def uri(name):
        return "data:image/jpeg;base64,"+base64.b64encode((folder/f"{name}-{tag}.jpg").read_bytes()).decode()
    score = {"y":"放入成功","n":"失败","w":"搬错","?":"未确认"}[r["结果"]]
    x, y = r["估计闭爪x"], r["估计闭爪y"]
    marker = ""
    if math.isfinite(x+y):
        marker = f'<path d="M{x-6} {y}h12 M{x} {y-6}v12" stroke="#061621" stroke-width="4"/><path d="M{x-6} {y}h12 M{x} {y-6}v12" stroke="white" stroke-width="2"/>'
    if r['类型']=='新配对':
        marker += f'<circle cx="{r["对应旧点x"]}" cy="{r["对应旧点y"]}" r="11" fill="none" stroke="#efddff" stroke-width="2" stroke-dasharray="3 2"/>'
    if "首帧预测x" in r:
        marker += f'<circle cx="{r["首帧预测x"]}" cy="{r["首帧预测y"]}" r="3.5" fill="#ffdb45" stroke="#111"/>'
    return f"""<article><h3>第 {i} 轮 · {r['类型']} · 抓{r['指令']}（{r['目标点']}）<b class="{r['结果']}">{score}</b></h3>
    <svg viewBox="202 172 244 205"><image href="{uri('color')}" width="640" height="480"/>
    <circle cx="{r['实测目标x']}" cy="{r['实测目标y']}" r="18" fill="none" stroke="#64ffdd" stroke-width="1.5"/>{marker}</svg>
    <p>闭爪距目标约 {r['距实际目标px']:.1f} px　·　腕部首帧{'检出' if r['腕部首帧目标色像素'] else '未检出'}目标色</p>
    <p>抬起阶段的夹爪开度读数约 {r['抬起阶段开度']:.1f}　·　<a href="grasp-{tag}.mp4">双相机录像</a></p>
    <details><summary>查看腕部首帧</summary><img src="{uri('wrist')}" alt="腕部首帧"></details></article>"""


def render(folder=RUN, version="V7", steps=20000):
    scores = pd.read_csv(folder/"pairing_analysis.csv")
    if len(scores)!=16:
        raise ValueError("请完成 16 轮测试并先更新分析文件")
    if (folder/"pairing_probe.csv").exists():
        probe = pd.read_csv(folder/"pairing_probe.csv")
        if probe.time.equals(scores.time):
            scores=probe
    counts=scores.groupby('类型')['结果'].apply(lambda x:(x=='y').sum())
    alt=scores[scores['类型']=='新配对'].dropna(subset=['距实际目标px'])
    nearer=(alt['距实际目标px']<alt['距旧配对目标px']).sum()
    changes=pd.read_csv(folder/"pairing_changes.csv")
    movement=changes['跟随比例'].dropna()
    scene=scores.groupby(['类型','布局','A点颜色'])['结果'].apply(lambda s: len(s)==2 and (s=='y').all())
    paired = "，".join(f"{name} {int(g.sum())}/{len(g)}" for name,g in scene.groupby(level=0))
    probe_text=""
    if "首帧预测距实际px" in alt:
        near_first=(alt["首帧预测距实际px"] < alt["首帧预测距旧配对px"]).sum()
        med = scores.groupby('类型')['首帧预测距实际px'].median()
        probe_text=f"<p>新配对中，首帧位置预测有 {near_first}/{len(alt)} 轮更靠近实际目标。首帧误差中位数从原配对的 {med['原配对']:.1f} px 增至新配对的 {med['新配对']:.1f} px。辅助分支的预测只用于分析。</p>"
    matches=[]
    for _, change in changes.iterrows():
        idx=[int(change[k]) for k in ("原轮次","新轮次")]
        card="".join(trial(scores.iloc[n-1], folder) for n in idx)
        matches.append(f"""<section><h2>第 {idx[0]} 轮与第 {idx[1]} 轮 · 固定干扰块，移动目标</h2>
        <p>目标移动 {change['目标移动px']:.1f} px，闭爪点沿该方向移动约 {change['闭爪沿目标方向移动px']:.1f} px。</p>
        <div>{card}</div></section>""")
    html=f"""<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
    <title>{version} {steps:,} 步配对对照 · 16 轮</title><style>
    body{{max-width:940px;margin:0 auto;padding:16px;background:#edf2f6;color:#24384a;font:16px/1.6 system-ui}}
    h1,h2,h3,p{{margin:.4em 0}}h1{{font-size:25px}}h2{{font-size:19px}}h3{{font-size:16px}}
    section,header{{background:white;margin-bottom:16px;border-radius:16px;padding:20px}}
    header{{background:#143245;color:white}}div{{display:grid;grid-template-columns:1fr 1fr;gap:16px}}
    svg,img,table{{width:100%;border-radius:10px}}table{{text-align:left}}th,td{{border-bottom:1px solid #dce2e6;padding:6px 4px}}
    b{{color:#ba4d2a;float:right}}b.y{{color:#00745c}}summary{{cursor:pointer;color:#136ab0}}article p{{font-size:14px}}
    @media(max-width:720px){{div{{display:block}}th,td{{font-size:13px}}article{{margin-top:1em}}}}</style>
    <header>SO-101 · SmolVLA {version} · {steps:,} 步<h1>原配对 {counts['原配对']}/8　新配对 {counts['新配对']}/8</h1>
    新配对中，{nearer}/{len(alt)} 轮的估计闭爪点离目标比离原搭档点更近。成功按人工评分统计。</header>
    <section><h2>相同点位，交换搭档</h2>
    <table><tr><th>分组</th><th>原配对</th><th>新配对</th><th>闭爪偏差中位数 (px)</th></tr>
    {table(scores,'目标点')}{table(scores,'指令')}</table>
    <p>保持方块位置和颜色相同，红、蓝两条指令均搬运成功的场景合计 {scene.sum()}/{len(scene)} 组，其中{paired}。</p>{probe_text}
    <p>{(movement>0).sum()}/{len(movement)} 组的闭爪点沿目标移动方向发生了位移。跟随比例范围为 {movement.min():.2f} 到 {movement.max():.2f}，1 代表在这个方向上移动了与目标相同的距离。</p>
    <p>绿圈为俯视首帧实际目标，白色十字为估计首次闭爪点。紫色虚线圈表示干扰块在原示教中对应的目标点。黄色点（若显示）为位置辅助分支的首帧预测。</p>
    <p>按同一指令、同一个干扰块计划点位组成 8 对。每轮实际初始位置可能有少量偏差。根据 48 条示教从关节读数反推闭爪点，留出布局的误差中位数为 2.3 px，抓空时可能更大。相机可见性和抓取区域可能相关，单轮不能证明因果。</p></section>
    {''.join(matches)}</html>"""
    (folder/"review.html").write_text(html,encoding='utf-8')


if __name__=="__main__":
    render()
