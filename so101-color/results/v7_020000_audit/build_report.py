"""Rebuild the stand-alone local report from the V7 CSVs and original first frames."""
import base64
import csv
from pathlib import Path
from string import Template
import pandas as pd
import numpy as np

out = Path(__file__).resolve().parent
run = out.parents[1]/'results_rollout/v7_020000'
summary = pd.read_csv(run/'color_trials.csv').iloc[:29]
d = pd.read_csv(out/'trials.csv')
assert len(d)==29 and list(summary.result)==list(d.result) and list(summary.color.str[0])==list(d.target)
d.to_csv(out/'trials_zh.csv',index=False,encoding='utf-8-sig',header=[
    '轮次','目标色 r红 b蓝','实机评分 y成功 n失败 w搬错','红x','红y','蓝x','蓝y','腕部首帧目标色像素数',
    '距最近同色训练位置px','干扰块距最近同色训练位置px','最近干扰块对应示教编号(从0开始)','对应配对x','对应配对y',
    '配对点与实际目标距离px','首帧辅助预测x','首帧辅助预测y','辅助预测距目标px','辅助预测距配对点px',
    '估计闭爪x','估计闭爪y','估计闭爪距目标px','估计闭爪距配对点px','估计闭爪距干扰块px','首次闭爪帧(从0开始)',
    '闭爪后20到29帧夹爪开度中位数','疑似持物','闭爪时实测底座角度','第45帧实测底座角度','第45帧指令底座角度','秒数'])
with (out/'pilot24.csv').open('w',encoding='utf-8-sig',newline='') as fh:
    w=csv.writer(fh)
    w.writerow(['序号','布局','A点x','A点y','A点颜色','B点x','B点y','B点颜色','指令','目标点','已录编号','备注'])
    n=0
    for i,a in enumerate([(322,327),(289,353),(279,312)]):
        for j,b in enumerate([(309,253),(350,257)]):
            layout=i*2+j+1
            for ca,cb in [('红','蓝'),('蓝','红')]:
                for p in (['A','B'] if layout%2 else ['B','A']):
                    n+=1
                    w.writerow([n,layout,*a,ca,*b,cb,ca if p=='A' else cb,p,'','仅为补录建议，使用V7原机位'])
def jpeg(path):
    return 'data:image/jpeg;base64,'+base64.b64encode(path.read_bytes()).decode()
def thumb(i):
    r=summary.iloc[i-1]
    return [jpeg(run/f'{pre}-{r.time}-{r.color}-trial{i}.jpg') for pre in ('color','wrist')]
def mark(x,y,color):
    return f'<circle cx="{x}" cy="{y}" r="18" fill="none" stroke="{color}" stroke-width="1.6"/>'
def panel(r):
    i=r.trial
    t,w=thumb(i)
    c='红' if r.target=='r' else '蓝'
    ok={'y':'成功','n':'失败','w':'搬错'}[r.result]
    status='检出' if r.wx_pixels>0 else '未检出'
    gx,gy=(r.rx,r.ry) if r.target=='r' else (r.bx,r.by)
    return f"""
    <article id="r{i}" class="{'focus' if i==24 else ''}">
    <h3>第 {i} 轮 · 抓{c} <b class="{r.result}">{ok}</b></h3>
    <div class="views">
    <svg viewBox="152 176 288 230" role="img" aria-label="俯视图和闭爪估计">
    <image href="{t}" width="640" height="480"/>
    {mark(r.rx,r.ry,'#ff8a74')}{mark(r.bx,r.by,'#7cddff')}
    <path d="M {gx} {gy} L {r.grip_x} {r.grip_y}" stroke="white" stroke-dasharray="3 2" stroke-width="1.2"/>
    <path d="M {r.grip_x-7} {r.grip_y}h14 M{r.grip_x} {r.grip_y-7}v14" stroke="black" stroke-width="4"/>
    <path d="M {r.grip_x-7} {r.grip_y}h14 M{r.grip_x} {r.grip_y-7}v14" stroke="#fff" stroke-width="2.2"/>
    <circle cx="{r.head_x}" cy="{r.head_y}" r="4.2" stroke="#172333" stroke-width="1" fill="#ffd34a"/>
    </svg>
    <img alt="腕部相机首帧" src="{w}">
    </div>
    <p>实际目标 ({gx:.0f}, {gy:.0f})　·　首帧辅助预测 ({r.head_x:.0f}, {r.head_y:.0f})　·　闭爪估计 ({r.grip_x:.0f}, {r.grip_y:.0f})</p>
    <p>估计闭爪偏差 <strong>{r.grip_goal:.1f} px</strong>　·　腕部首帧{status}目标色　·　抬起阶段夹爪开度 {r.grip_lift:.1f}</p></article>"""
panels=''.join(panel(r) for r in d.itertuples())
buttons=''.join(f'<button class="{r.result}" data-n="{r.trial}" aria-pressed="{str(r.trial==24).lower()}">{r.trial}</button>' for r in d.itertuples())
html=Template("""<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>SmolVLA V7 | 29 轮实机复盘</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f2f5f8;color:#172d40;font:16px/1.7 system-ui,sans-serif}
main{max-width:960px;margin:auto;padding:24px 16px}header,section{border-radius:15px;padding:clamp(16px,3vw,32px);margin:0 0 18px;background:#fff}
header{background:#112f45;color:#f7fafb}small{letter-spacing:.07em;color:#96e4d9}
h1,h2,h3,p{margin:0 0 10px}h1{font-size:clamp(22px,4vw,32px);line-height:1.4;margin-top:12px}h2{font-size:21px}
header p{color:#d3e5ed}.stats{display:flex;flex-wrap:wrap;gap:16px 30px}.stats b{font-size:24px;display:block;color:#a7e4df}
button,b.y,b.n,b.w{border:none;border-radius:6px;display:inline-block;padding:6px 10px;font:600 15px system-ui}
button{cursor:pointer;min-width:37px;margin:3px}.y{background:#ccf4e5;color:#005541}.n{background:#f4e6df;color:#913e26}.w{background:#efe1ff;color:#54267d}
button[aria-pressed=true]{outline:3px solid #163b55}article{display:none}article.focus{display:block}
nav{margin-bottom:17px}.views{display:grid;grid-template-columns:1fr 1fr;gap:8px;margin-bottom:10px}svg,img{width:100%;display:block;border-radius:8px;align-self:center}
aside{color:#536575;font-size:14px;margin:12px 0}strong{color:#005d5b}td,th{text-align:left;padding:7px;border-bottom:1px solid #dee8ed;font-size:15px}
table{width:100%;border-collapse:collapse;margin:12px 0}th{background:#e9f1f5}li{margin:6px 0}ol{padding-left:24px}
@media(max-width:560px){.views{grid-template-columns:1fr}td,th{font-size:13px;padding:4px}}
</style><main>
<header><small>SO-101　/　SmolVLA V7　/　20,000 步　/　2026.12.20</small>
<h1>目标在腕部视野外时，抓取更容易偏向熟悉的位置</h1>
<p>29 轮键盘选色实机测试。最后 6 轮固定红块、移动蓝块。结果支持模型会利用熟悉的摆放关系，但同一红块位置也能对应不同的抓取方向。</p>
<div class="stats"><span><b>11 / 29</b>搬运成功</span><span><b>3 / 13</b>指定红色</span><span><b>8 / 16</b>指定蓝色</span><span><b>2 / 6</b>最后六轮</span></div></header>
<section><h2>逐轮检查 · 点击轮次切换</h2>
<aside>绿色为成功，橙色为失败，紫色为记录的搬错。左图为俯视首帧局部，右图为腕部首帧。<br>红蓝圈为方块初始位置，黄色点为离线读取的位置辅助分支预测，白色十字为根据实测关节反推的首次闭爪点。两者均非直接测量的夹爪中心。</aside>
<nav>$buttons</nav>$panels
<aside>所有坐标均为原始 640 × 480 俯视图像素，向右、向下为正。腕部“未检出”仅指颜色阈值没有检出相应像素。预测使用首帧 JPEG 和当轮起始关节，实机还会根据后续图像更新动作。</aside></section>
<section><h2>红块固定，蓝块移了，预测跟着移了吗？</h2>
<p>第 24–29 轮红块中心稳定在 (322, 327) 附近。旧的 16 段示教中，红块在 (310, 328) 附近时，蓝块平均在 (346, 256)。补录的第 12 组也有红块约 (332, 332)、蓝块约 (362, 250) 的组合。</p>
<table><tr><th>轮次</th><th>蓝块 x</th><th>预测 x</th><th>估计闭爪 x</th><th>结果</th></tr>$rows</table>
<p>第 24、25、26、28 轮腕部首帧没有检测到蓝色。真实蓝块横坐标相差 47 像素，首帧预测横坐标仅相差 1.2 像素。第 29 轮蓝块出现在腕部画面时，预测跟随到了左边。第 27 轮蓝块也可见，但超出了示教的左边界，仍抓空。</p>
<p>第 13 和 15 轮呈现反方向的例子。红块均在 (332, 268) 附近，同样要求抓红色。蓝块从 (313, 321) 移至 (275, 350)，红块预测由 (346, 253) 变为 (333, 268)，估计闭爪偏差由 20.1 降至 4.2 像素。</p></section>
<section><h2>分开看定位、抓取和放置</h2>
<p>按人工评分，成功 11 轮、失败 16 轮、搬错 2 轮。首轮闭爪后 20–29 帧，夹爪开度中位数超过 10 的有 12 轮，其中 11 轮最终成功。第 7 轮录像显示抓起了红块，但最终评分为失败。另外 17 轮开度都小于 1，符合抓空或早期滑落。搬错标签保留原值，不能直接当成抓起了另一种颜色的次数。</p>
<table><tr><th>腕部首帧</th><th>指定红</th><th>指定蓝</th><th>总体</th></tr><tr><td>检出目标色</td><td>2 / 6</td><td>7 / 11</td><td>9 / 17</td></tr><tr><td>未检出</td><td>1 / 7</td><td>1 / 5</td><td>2 / 12</td></tr></table>
<p>这些测试没有随机分组。位置难度、颜色、朝向和腕部可见性同时在变，不能用两组的成功率差直接估计改相机后的收益。</p></section>
<section><h2>只在离线环境交换相机输入</h2>
<p>将最后 6 轮的俯视与腕部首帧交叉组成 36 对，固定第 24 轮关节和抓蓝色指令。表中为首段动作第 46–50 步底座角度均值，再对三个随机种子求平均。</p>
<table><tr><th>俯视来源</th><th>腕部来源</th><th>辅助预测 x</th><th>底座角度</th></tr>
<tr><td>24</td><td>24</td><td>353</td><td>−35.4°</td></tr><tr><td>29</td><td>24</td><td>353</td><td>−30.4°</td></tr><tr><td>24</td><td>29</td><td>282</td><td>−8.3°</td></tr><tr><td>29</td><td>29</td><td>272</td><td>−7.5°</td></tr></table>
<p>另取 14 张来自补录示教、能检出红色且未检出蓝色的腕部首帧，分别配上第 24 和 28 轮俯视图。预测与腕部来源示教中蓝块坐标的平均距离为 27.2 像素。把同一批蓝块坐标打乱配对后，全部组合平均距离为 35.0 像素。熟悉的配对有影响，模型也有偏向右侧区域的趋势。画面拼配会引入不真实的视角组合，无法单独证明红块是唯一原因。</p></section>
<section><h2>下一步怎么验证</h2><ol>
<li>先固定红块，把蓝块放在 (310, 251)、(343, 254)、(353, 260)，每个位置重复 3 轮。再固定蓝块，变动红块并重复。交替安排顺序，保持机位、胶带圈和起点一致。</li>
<li>补录 24 条做小规模对照。3 个下方点与 2 个上方点交叉，每组交换颜色并分别指定两个目标。保持原有 16 轮留出测试表独立，不挑选失败录像作为成功示教。</li>
<li>训练时比较原模型与新数据版本。先只变数据，仍不理想再测试接近前阶段随机遮蔽腕部视图或俯视图独立定位。分别记录首次夹对、抬起持稳、最终放入。</li></ol>
<aside>估算方法：用 48 条完整示教在首次夹爪开度由 ≥14 降至 &lt;14 的时刻取前四轴状态，拟合低阶多项式预测俯视目标中心。按 12 个布局逐组留出，误差中位数 2.3 像素，90 分位为 4.6 像素。抓空、碰动方块、超出范围时误差可能更大。位置辅助分支是训练诊断工具，不直接向机械臂发送坐标。全部实机成绩来自原始人工记录。</aside>
</section></main>
<script>document.querySelectorAll('button').forEach(b=>b.onclick=()=>{document.querySelector('article.focus').classList.remove('focus');document.getElementById('r'+b.dataset.n).classList.add('focus');document.querySelector('button[aria-pressed=true]').setAttribute('aria-pressed','false');b.setAttribute('aria-pressed','true')})</script></html>""")
rows=''.join(f'<tr><td>{r.trial}</td><td>{r.bx:.0f}</td><td>{r.head_x:.0f}</td><td>{r.grip_x:.0f}</td><td>{"成功" if r.result=="y" else "失败"}</td></tr>' for r in d.tail(6).itertuples())
(out/'report.html').write_text(html.substitute(panels=panels,buttons=buttons,rows=rows),encoding='utf-8')
