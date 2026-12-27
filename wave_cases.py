"""Build local teaching figures from verified EDB files. Never commit the rendered waveforms."""
import base64
import os
from pathlib import Path
from wave_eval import LOCK, PRED, RUN, ROOT, files, fingerprint, np, read, require, targets
from edb_fetch import DATA
from confirm import wfdb, FS, STEP, BEATS, N
from scipy.signal import resample_poly

os.environ.setdefault("MPLCONFIGDIR",str(ROOT/".mpl"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CASES = [("e0817",63,"漏检","卷积网络将这一段从重训回归的第 64 位提升至第 5 位。四次漏检中有一次在提示区内。"),
         ("e0302",113,"误检","模型把这段排在首位。提示区内有两次误检，十秒内共五次。"),
         ("e0305",130,"反例","提示区没有错误。模型选对了含错片段，但没有找准其中最值得看的那一秒。")]


def clock(t):
    return f"{t//60:02d}:{t%60:02d}"


def example(rid, j):
    with np.load(PRED/(rid+".npz")) as archive:
        p = dict(archive)
    require(fingerprint(p)==read(LOCK)["records"][rid],"Local prediction changed")
    sig = wfdb.rdrecord(str(DATA/rid), channels=[0], sampto=250*1800).p_signal[:,0]
    x = resample_poly(sig, FS, 250)[j*STEP:(j+1)*STEP]
    ann = wfdb.rdann(str(DATA/rid),"atr")
    ref = np.array([round(int(t)*FS/250) for t,k in zip(ann.sample,ann.symbol) if k in BEATS])
    truth = targets("edb",rid,p["primary"],N*STEP)[j]
    bins = p["wave"][j]
    peak = int(bins.sum(0).argmax())
    fig,(ax,bx)=plt.subplots(2,1,figsize=(10,4.1),sharex=True,gridspec_kw={"height_ratios":[2.1,1]})
    for a in (ax,bx):
        a.set_xlim(0,10)
        a.axvspan(peak,peak+1,color="#ffecbe",zorder=-1)
        a.grid(axis="x",color="#dae4e7",linewidth=.7)
        a.spines[["top","right","left"]].set_visible(False)
        a.tick_params(length=0,pad=5,colors="#274354")
    ax.plot(np.arange(STEP)/FS,x,color="#203f50",lw=1.1)
    bottom,top = x.min(),x.max()
    spread=max(.1,top-bottom)
    ax.set_ylim(bottom-.08*spread,top+.36*spread)
    ax.set_ylabel("mV")
    for positions,offset,color,marker,label in [(p["primary"],.24,"#057a6a","v","XQRS"),(ref,.08,"#784cba","D","Reference")]:
        pos = positions[positions//STEP==j]/FS-10*j
        ax.scatter(pos,np.full(len(pos),top+spread*offset),color=color,marker=marker,s=18,label=label)
    ax.legend(ncol=2,loc="lower right",bbox_to_anchor=(1,1),fontsize=9,frameon=False)
    bx.bar(np.arange(10)+.5,bins[0],width=.68,color="#057a6a",label="Miss")
    bx.bar(np.arange(10)+.5,bins[1],width=.68,bottom=bins[0],color="#b85326",label="Extra")
    bx.legend(ncol=2,loc="lower right",bbox_to_anchor=(1,1),fontsize=9,frameon=False)
    bx.set_ylabel("Predicted count")
    bx.set_xlabel("Time in segment (s)")
    bx.set_xticks(np.arange(11))
    fig.tight_layout(pad=.6)
    name = RUN/(rid+".png")
    fig.savefig(name,dpi=180)
    plt.close(fig)
    def rank(x):
        return int((x>x[j]).sum())+1
    return dict(file=name,peak=peak,truth=truth,cnn=rank(p["wave"].sum((1,2))),base=rank(p["pooled"]))


def main():
    files()
    files(labels=True)
    tabs,panels=[],[]
    for i,(rid,j,kind,note) in enumerate(CASES):
        a=example(rid,j)
        y=a["truth"]
        peak=a["peak"]
        require((a["cnn"],a["base"],peak,int(y.sum()),int(y[:,peak].sum()))==
                [(5,64,7,4,1),(1,21,6,5,2),(11,35,9,3,0)][i], "Recheck case description")
        tabs.append(f'<button onclick="show({i})">{rid}　{kind}</button>')
        png=base64.b64encode(a["file"].read_bytes()).decode()
        panels.append(f"""<section hidden><h2>{rid}　{clock(j*10)} – {clock(j*10+10)}</h2>
        <div class="stats"><b>重训回归　第 {a['base']} 位</b><b>卷积模型　第 {a['cnn']} 位</b>
        <b>建议核对　{clock(j*10+peak)} – {clock(j*10+peak+1)}</b></div>
        <img alt="心电波形、XQRS 自动标记、参考标注和双输出逐秒分数" src="data:image/png;base64,{png}">
        <p>上图中绿色三角为自动标记，紫色菱形为参考标注。下图绿色为预测漏检数，橙色为预测误检数。浅黄色为模型建议核对的一秒。</p>
        <div class="note">参考计数　漏检 {y[0].sum()} 次，误检 {y[1].sum()} 次，提示区内 {y[:,peak].sum()} 次。<br>{note}</div></section>""")
    html="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
    <title>ECGInspect · 卷积模型核查</title>
    <style>body{background:#f1f6f7;color:#133948;font:15px/1.65 "Microsoft YaHei",sans-serif;margin:0}main{max-width:1000px;margin:24px auto;padding:0 3%}
    h1{font-size:24px}h2{font-size:19px;margin:0 0 12px}button{font:inherit;background:white;color:#163746;border:1px solid #cfdde1;border-radius:7px;cursor:pointer;padding:8px 16px;margin:0 7px 8px 0}button[aria-pressed=true]{background:#086d60;color:white}
    section{margin-top:7px;background:white;padding:18px;border:1px solid #dae5e7;border-radius:14px}img{width:100%;display:block}
    .stats{display:flex;flex-wrap:wrap;gap:8px 30px;color:#06665b}.note{background:#edf7f5;border-left:4px solid #007464;padding:12px}p,footer{color:#516c77;font-size:14px}footer{margin-top:14px}</style>
    <main><h1>ECGInspect　从十秒复核队列到一秒定位</h1><p>每条记录选择 180 段中的前 18 段。以下为评测后选取的案例，参考标注仅用于核查。</p>"""
    html+="".join(tabs+panels)+"""<footer>来源　PhysioNet European ST-T Database 1.0.0 · DOI 10.13026/C2D59Z · ODC Attribution 1.0。仅供教学研究，不用于诊断。</footer></main>
    <script>function show(n){document.querySelectorAll('section').forEach((s,i)=>s.hidden=i!==n);document.querySelectorAll('button').forEach((b,i)=>b.setAttribute('aria-pressed',i===n))}show(0)</script></html>"""
    (RUN/"cases.html").write_text(html,encoding="utf8")


if __name__=="__main__":
    main()
