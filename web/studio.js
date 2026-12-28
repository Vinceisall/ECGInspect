"use strict";
const $=id=>document.getElementById(id);
const FS=360, STEP=3600;
const clock=s=>[Math.floor(s/60),Math.floor(s%60)].map(x=>String(x).padStart(2,"0")).join(":");
let pair=null,record=null,index=-1,signal=null,queue=[],order=[],beats=[],undo=[],dirty=false,busy=false;
let sort="score",budget="10%";
let task=null;
const state=i=>record.states[i];
const original=()=>record.segments[index].primary;
const endpoint=()=>"/api/records/"+record.id;
const btn=(label,action)=>{const el=document.createElement("button");el.textContent=label;el.onclick=action;return el;};
const text=(tag,value)=>{const el=document.createElement(tag);el.textContent=value;return el;};
function notify(msg="",mode=""){
  $("message").hidden=!msg;
  $("message").className=mode;
  $("message").textContent=msg;
  if(mode==="error")$("message").scrollIntoView({block:"nearest"});
}
async function request(url,options={}){
  const response=await fetch(url,{...options,headers:{"X-ECGInspect":"studio",...options.headers}});
  if(!response.ok){
    const info=await response.json().catch(()=>({}));
    throw Error(typeof info.detail==="string"?info.detail:"操作未完成，请检查输入或本机服务");
  }
  if(response.headers.get("content-type").includes("application/octet-stream")){
    const values=new Float32Array(await response.arrayBuffer());
    if(values.length!==STEP)throw Error("片段数据长度不正确");
    return values;
  }
  return response.json();
}
async function run(task,loading=""){
  if(busy)return;
  busy=true;
  $("planner").inert=$("workspace").inert=$("library").inert=true;
  notify(loading,"busy");
  try{const result=await task();notify(result||"");}
  catch(e){notify(e.message==="Failed to fetch"?"连接不到本机服务，请确认启动窗口仍在运行。":e.message,"error");}
  finally{busy=false;$("planner").inert=$("workspace").inert=$("library").inert=false;}
}
function pick(files){
  pair=null;$("analyze").disabled=true;
  const list=Array.from(files);
  const h=list.find(f=>f.name.endsWith(".hea")),d=list.find(f=>f.name.endsWith(".dat"));
  if(!h||!d||list.length!==2||h.name.slice(0,-4)!==d.name.slice(0,-4)){
    $("filesTitle").textContent="请选择同名的两个文件";
    $("filesDetail").textContent="例如 105.hea 和 105.dat，无需选择 .atr";
    return;
  }
  pair=[h,d];
  $("filesTitle").textContent=h.name+"　+　"+d.name;
  $("filesDetail").textContent=(d.size/1048576).toFixed(2)+" MiB · 读取首导联";
  $("analyze").disabled=false;
}
$("pick").onclick=()=>$("files").click();
$("files").onchange=e=>{pick(e.target.files);e.target.value=""};
$("drop").ondragover=e=>{e.preventDefault();$("drop").classList.add("over")};
$("drop").ondragleave=()=>$("drop").classList.remove("over");
$("drop").ondrop=e=>{e.preventDefault();$("drop").classList.remove("over");pick(e.dataTransfer.files)};
function importRecord(example){
  run(async()=>{
    const opts={method:"POST"};
    if(!example){
      const form=new FormData();
      form.append("header",pair[0]);form.append("wave",pair[1]);opts.body=form;
    }
    const {id,reused}=await request(example?"/api/sample":"/api/import",opts);
    await loadRecord(id);
    return reused?"已恢复相同记录及其复核进度。":"分析完成，已保存 "+record.windows+" 个片段。";
  },"正在本机检查文件、检测心搏并计算复核顺序，请稍候…");
}
$("sample").onclick=()=>importRecord(true);
$("analyze").onclick=()=>importRecord(false);
const mayLeave=()=>!dirty||confirm("当前片段有未保存的修改，确定放弃吗？");
window.addEventListener("beforeunload",e=>{if(dirty||busy){e.preventDefault();e.returnValue="";}});
function page(editor,planning=false){
  $("library").hidden=editor||planning;$("workspace").hidden=!editor;
  $("planner").hidden=!planning;
  $("scheduleNav").toggleAttribute("aria-current",planning);
  $("home").toggleAttribute("aria-current",!editor&&!planning);
  $("resume").toggleAttribute("aria-current",editor);
  $("resume").hidden=!record;
  window.scrollTo(0,0);
}
async function library(){
  const rows=await request("/api/records");
  dirty=false;page(false);
  $("total").textContent=rows.length+" 条";
  const list=$("saved");list.replaceChildren();
  if(!rows.length){
    const empty=text("p","暂无记录。可先加载公开样例，或选择一对 WFDB 文件。");
    empty.className="empty";list.append(empty);
  }
  for(const row of rows){
    const box=document.createElement("div");box.className="record";
    const info=document.createElement("div"),summary=document.createElement("div");summary.className="summary";
    info.append(text("b",row.name+"  ·  "+row.lead),
      text("small",clock(row.windows*10)+" 波形　/　原采样率 "+row.original_fs+" Hz　/　"+new Date(row.created).toLocaleString("zh-CN")));
    summary.append(text("b",row.done+" / "+row.windows+" 段"),text("small","已确认 / 全部片段"));
    const flag=text("span",row.known?"训练样例 "+row.known:"本地导入");flag.className="badge";
    box.append(info,flag,summary,btn("打开复核　→",()=>run(()=>loadRecord(row.id))));
    list.append(box);
  }
}
$("home").onclick=()=>{if(mayLeave())run(library)};
$("resume").onclick=()=>{if($("workspace").hidden&&record)run(()=>task?openSchedule(task.id):loadRecord(record.id))};
$("reload").onclick=()=>run(library);
const ratioMode=m=>m==="ratio"||m==="hybrid";
function value(row,method){
  const diff=row.only_x+row.only_g;
  if(ratioMode(method))return diff/Math.max(1,row.primary.length+row.secondary.length);
  return method==="diff"?diff:method==="time"?-row.index:row[method];
}
function byMethod(data,m){
  const rows=data.segments;
  return rows.map(r=>r.index).sort((a,b)=>value(rows[b],m)-value(rows[a],m)||
    (m==="hybrid"?rows[b].score-rows[a].score:0)||a-b);
}
function plan(data,m,b){
  const sorted=m==="risk"?data.risk.plans[parseInt(b,10)].order:byMethod(data,m);
  if(lowMode(m))sorted.sort((a,b)=>Number(data.ensemble.low[b])-Number(data.ensemble.low[a]));
  const pool=lowMode(m)?sorted.filter(i=>data.ensemble.low[i]):sorted;
  const selected=pool.slice(0,Math.ceil(data.windows*parseInt(b,10)/100));
  return [sorted,selected,selected.find(i=>!data.states[i]?.done)??selected[0]??sorted[0]];
}
const sumRates=arr=>arr.reduce((a,b)=>a+b,0);
const lowMode=m=>["audit","guard","consensus"].includes(m);
const oodMode=m=>lowMode(m)||m==="distance"||m==="spectral";
const deepMode=m=>oodMode(m)||m==="deep"||m==="center"||m==="average";
const isolated=m=>m==="isoError"||m==="isoNoise";
const noiseMode=m=>m==="noise"||m==="isoNoise";
const multiMode=m=>isolated(m)||m==="multi"||m==="noise";
const multiKeys=m=>isolated(m)?["isoView","isoError","isoNoise"]:["multiView","multi","noise"];
const pairMode=m=>m==="both"||m==="jointBase";
const rankModes=["rank_count","rank_pair","rank_soft","rank_pure","rank_previous","rank_ftcount","rank_ftpure"];
const costNames={"cost_equal":"等权排序","cost_sqrt":"平方根加权","cost_linear":"线性加权","cost_count":"同程计数","cost_base":"原强基线","cost_prior":"上轮纯排序","cost_uniform":"等权换位","cost_swap":"代价换位"};
const costModes=Object.keys(costNames);
const costMode=m=>costModes.includes(m);
const rankMode=m=>rankModes.includes(m)||costMode(m);
const rankBase=m=>costMode(m)?({cost_equal:"cost_linear",cost_swap:"cost_count",cost_uniform:"cost_count",cost_count:"cost_swap"}[m]||"cost_equal"):({rank_count:"rank_pure",rank_previous:"rank_ftpure",rank_ftpure:"rank_previous",rank_ftcount:"rank_previous"}[m]||"rank_count");
async function attachRanking(data,method){
  const cost=costMode(method),keys=cost?costModes:rankModes,cache=cost?"hasCost":"hasRanking";
  if(data[cache])return;
  const d=await request("/api/records/"+data.id+(cost?"/cost-scores":"/rank-scores"));
  for(const k of keys){
    if(!Array.isArray(d[k])||d[k].length!==data.windows||!d[k].every(Number.isFinite))
      throw Error("排序结果不完整，请打开 v0.16 工作台");
  }
  for(const row of data.segments)for(const k of keys)row[k]=d[k][row.index];
  data[cache]=true;
}
const waveMode=m=>pairMode(m)||multiMode(m)||deepMode(m)||m==="cnn"||m==="transfer"||m==="risk";
function viewFor(s,m){
  if(pairMode(m))return s.paired[m];
  return multiMode(m)?s[multiKeys(m)[0]]:deepMode(m)?s.ensemble:s;
}
async function attachPair(data){
  if(data.segments[0]?.paired)return;
  const d=await request("/api/records/"+data.id+"/robust-scores");
  for(const model of [d.both,d.joint]){
    if(model?.rates?.length!==data.windows||!model.rates.every(a=>a.length===2&&
       a.every(b=>b.length===10&&b.every(x=>Number.isFinite(x)&&x>=0))))
      throw Error("鲁棒性实验结果不完整，请打开 v0.14 工作台");
  }
  data.segments.forEach((s,i)=>{
    s.paired={};
    for(const m of ["jointBase","both"]){
      const bins=(m==="both"?d.both:d.joint).rates[i],seconds=bins[0].map((v,j)=>v+bins[1][j]);
      s.paired[m]={bins,seconds,peak:seconds.indexOf(Math.max(...seconds))};
      s[m]=sumRates(seconds);
    }
  });
}
function renderPair(s){
  const ranks=["jointBase","both"].map(m=>byMethod(record,m).indexOf(index)+1);
  $("jointRank").textContent="普通联合　"+s.jointBase.toFixed(3)+" 次 · 第 "+ranks[0]+" 位";
  $("bothRank").textContent="配对与投影　"+s.both.toFixed(3)+" 次 · 第 "+ranks[1]+" 位";
  const before=ranks[0]<=queue.length,after=ranks[1]<=queue.length;
  $("pairChange").textContent=before===after?(after?"两组均入选":"两组均未选"):(after?"仅配对与投影入选":"仅普通联合入选");
}
async function attachMulti(data,method){
  const [key,err,noise]=multiKeys(method);
  if(data.segments[0]?.[key])return;
  const d=await request("/api/records/"+data.id+(isolated(method)?"/isolated-scores":"/multi-scores"));
  const valid=(v,n)=>Array.isArray(v)&&v.length===n&&v.every(x=>Number.isFinite(x)&&x>=0);
  if(d.rates?.length!==data.windows||d.prob?.length!==data.windows||
    !d.rates.every(a=>a.length===2&&a.every(b=>valid(b,10)))||
    !d.prob.every(a=>valid(a,4)&&Math.abs(sumRates(a)-1)<.00001))
    throw Error("多任务模型结果不完整，请打开 v0.14 工作台");
  data.segments.forEach((s,i)=>{
    const bins=d.rates[i],seconds=bins[0].map((v,j)=>v+bins[1][j]);
    s[key]={bins,seconds,peak:seconds.indexOf(Math.max(...seconds)),prob:d.prob[i]};
    s[err]=sumRates(seconds);
    s[noise]=1-d.prob[i][0];
  });
}
function renderMulti(s){
  const [key,err,noise]=multiKeys(sort);
  const names=["未注入","基线漂移","肌电干扰","电极运动"],p=s[key].prob;
  const top=p.indexOf(Math.max(...p));
  $("multiSummary").textContent=(isolated(sort)?"冻结计数网络 · ":"")+"最接近的训练类别 · "+names[top];
  $("multiRanks").textContent="错误排名 "+(byMethod(record,err).indexOf(index)+1)+"　干扰排名 "+(byMethod(record,noise).indexOf(index)+1);
  $("noiseBars").replaceChildren();
  names.forEach((name,i)=>{
    const el=text("span",name+" "+p[i].toFixed(3));
    el.style.setProperty("--share",p[i]*100+"%");
    $("noiseBars").append(el);
  });
}
async function attachDeep(data){
  if(data.ensemble)return;
  const d=await request("/api/records/"+data.id+"/deep-scores");
  if(d.members?.length!==5||d.bins?.length!==data.windows||
     ![...d.members,d.deep,d.head,d.center,d.interaction,d.joint,d.average].every(a=>a?.length===data.windows))
    throw Error("深度集成结果不完整，请打开 v0.11 工作台");
  data.ensemble=d;
  data.segments.forEach((s,i)=>{
    s.center=d.center[i];s.deep=d.deep[i];s.audit=s.distance=d.distance?.[i];
    s.guard=d.guard?.[i];s.spectral=d.spectral?.[i];s.consensus=s.center;
    const bins=d.bins[i],seconds=bins[0].map((v,j)=>v+bins[1][j]);
    s.average=d.average[i];
    s.ensemble={bins,seconds,peak:seconds.indexOf(Math.max(...seconds))};
  });
}
function renderDeep(s){
  const d=record.ensemble,i=s.index;
  $("oodPanel").hidden=!oodMode(sort);
  if(oodMode(sort)){
    const cutoff=d.cut.distance,high=s.distance>cutoff;
    $("oodPanel").className=high?"flag":"";
    $("oodLabel").textContent=(high?"超出参照范围":"未超提示线")+" · 距离 "+s.distance.toFixed(3);
    $("oodCut").textContent="中线为提示线 "+cutoff.toFixed(3);
    $("oodFill").style.width=Math.min(100,50*s.distance/cutoff)+"%";
    const band=["0.2–1","1–5","5–15","15–35","35–55"][d.band[i]];
    $("bandInfo").textContent=(record.windows<12?"记录较短，频谱比较仅供参考。":"")+
      "局部频谱偏移 "+s.spectral.toFixed(2)+(s.spectral>0?" · 最大偏移频带 "+band+" Hz":"")+
      (d.low[i]?" · 排查分数 "+s.guard.toPrecision(3):"");
    $("oodInfo").textContent=(d.low[i]?"五网一致低分":"不满足一致低分条件")+" · 最高预测 "+Math.max(...d.members.map(v=>v[i])).toFixed(3)+" 次 · 距离排名 "+(byMethod(record,"distance").indexOf(i)+1)+"/"+record.windows;
  }
  $("deepTotal").textContent="交叉均值 "+s.center.toFixed(4)+" 次 · 网络标准差 "+s.deep.toPrecision(3);
  $("deepRank").textContent="校正计数排名 "+(byMethod(record,"center").indexOf(i)+1)+" · 分歧排名 "+(byMethod(record,"deep").indexOf(i)+1);
  $("deepMembers").replaceChildren();
  d.members.forEach((v,k)=>{
    const item=text("div","");
    item.append(text("small",k===0?"原网络":"重训 "+k),text("b",v[i].toFixed(4)));
    $("deepMembers").append(item);
  });
  const total=d.joint[i]**2;
  $("deepShares").hidden=d.fallback||!total;
  $("deepBar").replaceChildren();
  if(d.fallback||!total){
    $("deepNote").textContent=d.fallback?"模板证据不足，各网络采用保守校准，暂停解释校正层作用。":"该片段未测得模型间波动。";
    return;
  }
  const labels=["网络","校正层","交互项"];
  $("deepNote").textContent="本段方差构成　"+["deep","head","interaction"].map((k,j)=>{
    const pct=100*d[k][i]**2/total;
    const bar=text("span","");bar.style.width=pct+"%";bar.title=labels[j]+" "+pct.toFixed(2)+"%";
    $("deepBar").append(bar);
    return labels[j]+" "+pct.toFixed(1)+"%";
  }).join("　");
}
async function attachWave(data,method){
  if(rankMode(method))return attachRanking(data,method);
  if(!waveMode(method))return;
  if(pairMode(method))return attachPair(data);
  if(multiMode(method))return attachMulti(data,method);
  if(deepMode(method)){
    await attachDeep(data);
    const d=data.ensemble;
    if(oodMode(method)&&(!d.cut||![d.low,d.distance,d.guard,d.spectral,d.band].every(a=>a?.length===data.windows)))
      throw Error("当前服务缺少 OOD 模型，请打开 v0.12 的新地址");
    return;
  }
  function checkRisk(source){
    if(method==="risk"&&(!source.risk||!source.transfer))throw Error("请启动 v0.10 工作台并打开新版本的地址");
  }
  if(data.segments[0]?.bins){
    checkRisk(data);
    if(method==="transfer"&&!data.transfer)throw Error("请重启 v0.9 工作台并刷新页面");
    return;
  }
  const result=await request("/api/records/"+data.id+"/wave-scores");
  if(result.model!=="wave-v1"||result.bins.length!==data.windows)throw Error("卷积预测长度不符");
  if(method==="transfer"&&!result.transfer)throw Error("请重启 v0.9 工作台并刷新页面");
  checkRisk(result);
  data.risk=result.risk;
  data.transfer=result.transfer;
  data.calibration=result.calibration;
  // Frozen low-count exponent from calibration/later/lock.json.
  const exponent=1.2756513829975191;
  data.guardedTotal=0;
  data.segments.forEach((s,i)=>{
    s.bins=result.bins[i];s.cnn=sumRates(s.bins[0])+sumRates(s.bins[1]);
    s.transfer=result.transfer?.windows[i];s.risk=s.transfer;
    s.guarded=s.cnn<1?s.cnn**exponent:s.cnn;
    data.guardedTotal+=s.guarded;
    s.seconds=s.bins[0].map((v,k)=>v+s.bins[1][k]);
    s.peak=s.seconds.indexOf(Math.max(...s.seconds));
  });
}
async function loadRecord(id){
  const data=await request("/api/records/"+id);
  await attachWave(data,sort);
  const [ranked,selected,target]=plan(data,sort,budget);
  const wave=await request("/api/records/"+id+"/windows/"+target);
  task=null;
  displayRecord(data,ranked,selected,target,wave);
}
function displayRecord(data,ranked,selected,target,wave){
  record=data;order=ranked;queue=selected;
  $("orderBar").hidden=$("taskBar").hidden=!task;
  $("sortLabel").hidden=$("budgetLabel").hidden=!!task;
  $("export").textContent=task?"导出本条记录":"导出 JSON";
  $("recordTitle").textContent="记录 "+data.name+" · "+data.lead;
  $("recordInfo").textContent=clock(data.windows*10)+" 有效波形　/　"+data.windows+" 段　/　"+data.original_fs+" Hz → 360 Hz";
  $("training").textContent=(data.known?"此信号来自模型开发集 "+data.known+"，仅供体验。":"未使用专家标注。")+
    "卷积模型研发资料包括 MIT-BIH 开发集、SVDB 和 INCART 子集。尾部不足 10 秒的 "+(data.seconds-data.windows*10).toFixed(2)+" 秒不参与排序。";
  $("export").href=endpoint()+"/export";
  page(true);show(target,wave);
}
function changePlan(){
  const pendingSort=$("sort").value,pendingBudget=$("budget").value;
  $("sort").value=sort;$("budget").value=budget;
  if(!mayLeave())return;
  run(async()=>{
    await attachWave(record,pendingSort);
    const [ranked,selected,target]=plan(record,pendingSort,pendingBudget);
    const wave=await request(endpoint()+"/windows/"+target);
    $("sort").value=sort=pendingSort;$("budget").value=budget=pendingBudget;
    order=ranked;queue=selected;show(target,wave);
  });
}
$("sort").onchange=$("budget").onchange=changePlan;
function show(i,wave){
  index=i;signal=wave;undo=[];dirty=false;
  beats=[...(state(i)?.beats??original())];$("note").value=state(i)?.note??"";
  $("edit").checked=false;
  render();
}
async function jump(i){
  const wave=await request(endpoint()+"/windows/"+i);
  show(i,wave);
}
function navigate(i){
  if(index!==i&&mayLeave())run(()=>jump(i));
}
$("prev").onclick=()=>navigate(index-1);
$("next").onclick=()=>navigate(index+1);
function render(){
  const s=record.segments[index];
  $("pageNav").hidden=true;
  $("queueHeading").textContent=task?"记录 / 起始时间":"起始时间";
  $("queueComparison").hidden=true;
  if(task)renderTaskQueue();
  else renderSingleQueue();
  renderSignal(s);
}
function renderSingleQueue(){
  const completed=queue.filter(i=>state(i)?.done).length;
  $("progress").max=Math.max(1,queue.length);$("progress").value=completed;
  $("count").textContent=completed+" / "+queue.length+" 段";
  $("col").textContent=rankMode(sort)?"优先分":ratioMode(sort)?"分歧比例":{isoNoise:"干扰分数",isoError:"预计错误",both:"预计错误",jointBase:"对照计数",multi:"预计错误",noise:"干扰分数",score:"模型分数",cnn:"卷积分数",center:"交叉均值",average:"五网均值",deep:"网络分歧",distance:"特征距离",audit:"特征距离",spectral:"频谱偏移",guard:"排查分数",consensus:"校正计数",transfer:"自适应分数",risk:"校正分数",rr_ms:"偏差 ms",time:"序号",diff:"分歧次数"}[sort];
  const added=new Set();
  if(oodMode(sort)){
    const d=record.ensemble,low=d.low.filter(Boolean).length;
    const flags=queue.filter(i=>d.distance[i]>d.cut.distance).length;
    $("queueComparison").hidden=false;
    $("queueComparison").textContent=lowMode(sort)&&!low?"没有一致低分候选，当前仅浏览波形。":
      "全记录 "+low+" 段一致低分。本队列 "+flags+" 段超出距离提示线。"+(lowMode(sort)?"候选不足不补位。":"");
  }else if(sort==="score"||rankMode(sort)||waveMode(sort)||ratioMode(sort)){
    const baseline=new Set(byMethod(record,rankMode(sort)?rankBase(sort):pairMode(sort)?(sort==="both"?"jointBase":"both"):multiMode(sort)?multiKeys(sort)[noiseMode(sort)?1:2]:deepMode(sort)?(sort==="deep"?"center":"deep"):["transfer","risk"].includes(sort)?"cnn":"ratio").slice(0,queue.length));
    queue.forEach(i=>{if(!baseline.has(i))added.add(i)});
    $("queueComparison").hidden=false;
    $("queueComparison").textContent=rankMode(sort)?"相比"+({...costNames,rank_count:"整条计数",rank_previous:"强计数基线",rank_pure:"仅排序",rank_ftpure:"纯排序微调"}[rankBase(sort)])+"，换入 "+added.size+" 段。分数只用于排序。"+(record.windows===180&&queue.length===18?"":"研究主预算为 180 段选 18 段。"):pairMode(sort)?"相比"+(sort==="both"?"普通联合":"配对与投影")+"，换入 "+added.size+" 段。":multiMode(sort)?"相比"+(noiseMode(sort)?"检测错误":"干扰定位")+"队列，换入 "+added.size+" 段。":deepMode(sort)?"相比"+(sort==="deep"?"校正计数":"网络分歧")+"，换入 "+added.size+" 段。":["transfer","risk"].includes(sort)?"相比原始卷积排序，换入 "+added.size+" 段。":sort==="ratio"?"未匹配标记数除以两算法标记总数。同分时按时间先后。":
      (sort==="hybrid"?"比例相同时模型分数高的优先。":"")+"相比按分歧比例排序（同分按时间），换入 "+added.size+" 段。";
  }
  $("queue").replaceChildren();
  queue.forEach(i=>{
    const b=btn("",()=>navigate(i)), v=value(record.segments[i],sort);
    b.className="entry";b.toggleAttribute("aria-current",i===index);
    b.append(text("b",clock(i*10)),text("em",(added.has(i)?"换入 ":"")+(state(i)?.done?"已确认":state(i)?"草稿":"")),
      text("span",ratioMode(sort)?(100*v).toFixed(1)+"%":(sort==="score"||rankMode(sort)||waveMode(sort))?v.toFixed(3):sort==="time"?i+1:v));
    $("queue").append(b);
  });
  scrollToCurrent();
}
function scrollToCurrent(){
  const current=$("queue").querySelector("[aria-current]");
  if(current){
    const box=$("queue"),y=current.getBoundingClientRect().top-box.getBoundingClientRect().top;
    if(y<0||y+current.offsetHeight>box.clientHeight)box.scrollTop+=y-box.clientHeight/2;
  }
}
function renderRisk(s){
  const r=record.risk,p=r.plans[parseInt(budget,10)];
  $("riskStatus").textContent=r.fallback?"记录过短或模板证据不足，保留卷积队列":
    "换入 "+p.accepted+" 段 · 保留原段 "+(p.pairs.length-p.accepted)+" 对 · 共复核 "+p.k+" 段";
  $("riskBounds").textContent=r.bounds?"本段校正分数 P10–P90　"+r.bounds[s.index].map(v=>v.toFixed(4)).join(" – "):"暂停估计分数范围";
  $("riskTotal").textContent=r.interval?"半小时检测错误总数　"+r.total.toFixed(1)+" 次 · 名义 90% 预测区间 "+r.interval.join(" – ")+" 次":
    "仅为模板充分的完整 180 段提供计数区间。";
  $("riskPairs").replaceChildren();
  $("riskDetails").hidden=!p.pairs.length;
  for(const pair of p.pairs){
    const line=text("div","");line.className="row";
    const link=(msg,i)=>btn(msg+clock(i*10),()=>navigate(i));
    line.append(text("b",pair.accepted?"换入":"保留原段"),link("候选 ",pair.incoming),link("原段 ",pair.outgoing),
      text("span","支持 "+pair.votes+"/"+r.boot+" · 差值 P10 "+pair.lower.toPrecision(3)));
    $("riskPairs").append(line);
  }
}
function renderSignal(s){
  $("rank").textContent=!task&&lowMode(sort)&&!record.ensemble.low[index]?"非一致低分候选 · 队列外":(task?"本记录内排名 ":"第 ")+(order.indexOf(index)+1)+" / "+record.windows+" 位　·　"+(queue.includes(index)?"队列内":"队列外");
  $("time").textContent=clock(index*10)+" – "+clock(index*10+10);
  $("prev").disabled=!index;$("next").disabled=index===record.windows-1;
  const cnn=!task&&waveMode(sort),ranking=!task&&rankMode(sort),key=(cnn||ranking)?sort:"score";
  const deep=cnn&&deepMode(sort),multi=cnn&&multiMode(sort),pair=cnn&&pairMode(sort),view=cnn?viewFor(s,sort):s;
  $("pairPanel").hidden=!pair;
  if(pair)renderPair(s);
  $("multiPanel").hidden=!multi;
  if(multi)renderMulti(s);
  $("deepPanel").hidden=!deep;
  if(deep)renderDeep(s);
  $("modelLabel").textContent=task?.priorities?"计数网络分数":ranking?"复核优先分":pair?"预计检测错误数":multi?(noiseMode(sort)?"干扰分数":"多任务预计错误数"):deep?({distance:"特征距离",audit:"特征距离",spectral:"频谱偏移",guard:"排查分数",consensus:"校正计数",deep:"网络标准差",center:"交叉均值",average:"五网均值"}[sort]):cnn&&sort==="risk"?"换位前校正分数":cnn&&sort==="transfer"?"自适应排序分数":cnn?"卷积预测总数":"融合模型分数";
  $("localMap").hidden=!cnn;
  if(cnn){
    $("peakSecond").textContent="建议核对 "+clock(index*10+view.peak)+" – "+clock(index*10+view.peak+1);
    $("headCounts").textContent="本段预测　漏检 "+sumRates(view.bins[0]).toFixed(2)+"　误检 "+sumRates(view.bins[1]).toFixed(2);
    const c=record.calibration;
    const active=sort==="transfer";
    $("transferPanel").hidden=!active;
    if(active){
      const t=record.transfer;
      $("transferDelta").textContent="本段　"+s.cnn.toFixed(3)+" → "+s.transfer.toFixed(3)+" 次";
      $("transferRank").textContent="排名　"+(byMethod(record,"cnn").indexOf(index)+1)+" → "+(order.indexOf(index)+1);
      $("transferContext").textContent=(t.fallback?"模板证据不足，退回保守校准":
        "一致标记 "+t.anchors+" 个 · 典型 RR "+t.rr_ms+" ms · 模板一致性 "+t.consistency.toFixed(2))+
        " · 全记录 "+c.raw.toFixed(1)+" → "+t.total.toFixed(1)+" 次";
    }
    const risk=sort==="risk";
    $("riskPanel").hidden=!risk;
    if(risk)renderRisk(s);
    $("countPanel").hidden=!c||active||risk||deep||multi||pair;
    if(c&&!active&&!risk&&!deep&&!multi&&!pair){
      const pair=(x,y)=>x.toFixed(2)+" → "+y.toFixed(2)+" 次";
      const updateCounts=()=>{
        const guard=$("calKind").value!=="power";
        $("countWindow").textContent="本段原始 → 校准　"+pair(s.cnn,guard?s.guarded:c.windows[index]);
        $("countTotal").textContent="全记录　"+pair(c.raw,guard?record.guardedTotal:c.estimate);
      };
      $("calKind").onchange=updateCounts;
      updateCounts();
    }
    $("secondBins").replaceChildren();
    view.seconds.forEach((v,i)=>{
      const bin=text("span",i+" s");
      bin.title="预测漏检 "+view.bins[0][i].toFixed(3)+" · 误检 "+view.bins[1][i].toFixed(3);
      bin.style.backgroundColor="rgba(231,150,46,"+(.05+.65*v/Math.max(.00001,view.seconds[view.peak]))+")";
      $("secondBins").append(bin);
    });
  }
  $("score").textContent=s[key].toFixed(3);$("difference").textContent=s.only_x+" / "+s.only_g+" 次";$("rr").textContent=s.rr_ms+" ms";
  $("end").textContent=clock(record.windows*10);
  const max=Math.max(...record.segments.map(v=>v[key]),0.001);
  $("timeline").replaceChildren();
  record.segments.forEach(row=>{
    const b=btn("",()=>navigate(row.index));
    b.style.height=Math.max(9,100*Math.sqrt(row[key]/max))+"%";
    b.title=clock(row.index*10)+" · 模型分数 "+row[key].toFixed(3);
    b.setAttribute("aria-label",b.title);
    b.toggleAttribute("aria-current",row.index===index);
    if(queue.includes(row.index))b.className="selected";
    $("timeline").append(b);
  });
  indicators();draw();
}
function indicators(){
  $("beats").textContent="自动 "+original().length+" 个 · 当前 "+beats.length+" 个";
  $("undo").disabled=!undo.length;
  $("original").disabled=String(beats)===String(original());
  $("revision").textContent=state(index)?"版本 "+state(index).revision:"尚未保存";
  $("history").disabled=!state(index);
  $("status").textContent=dirty?"修改尚未保存":state(index)?.done?"已确认并保存":state(index)?"草稿已保存":"等待复核";
  $("draft").textContent=state(index)?.done?"改为草稿":"保存为草稿";
  const more=task?task.queue.some(item=>!isCurrent(item)&&!item.done):queue.some(i=>i!==index&&!state(i)?.done);
  $("done").textContent=more?"确认并查看下一段":"确认本段";
}
function changed(){dirty=true;indicators()}
$("note").oninput=changed;
function save(done){
  run(async()=>{
    const body={revision:state(index)?.revision??0,beats,done,note:$("note").value};
    const saved=await request(endpoint()+"/windows/"+index,
      {method:"PUT",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)});
    record.states[index]=saved;dirty=false;undo=[];
    if(task){
      syncQueue();
      render();
      const next=task.queue.find(item=>!item.done);
      if(done&&next)await openItem(task,next);
      return !done?"已保存本段草稿。":next?"已保存并转到下一段。":"批量复核任务已完成。";
    }
    render();
    const next=queue.find(i=>!state(i)?.done);
    if(done&&next!==undefined)await jump(next);
    return done?(next===undefined?"当前队列已完成，复核结果已写入本机数据库。":"已保存并切换到下一段。"):"已保存本段草稿。";
  });
}
$("draft").onclick=()=>save(false);$("done").onclick=()=>save(true);
$("closeHistory").onclick=()=>$("versions").close();
function loadVersion(snapshot){
  if(!mayLeave())return;
  beats=[...snapshot.beats];$("note").value=snapshot.note;
  undo=[];$("edit").checked=false;
  $("versions").close();changed();draw();
  notify("已载入版本 "+snapshot.revision+" 的标记和备注，请核对后再保存。");
}
$("history").onclick=()=>run(async()=>{
  const data=await request(endpoint()+"/export");
  if(data.states[index]?.revision!==state(index)?.revision)
    throw Error("其他窗口已更新本段，请保留你的修改内容并刷新后核对。");
  const list=$("snapshots");list.replaceChildren();
  $("historyTitle").textContent=clock(index*10)+" · 修订历史";
  for(const item of data.changes.filter(row=>row.index===index).reverse()){
    const box=document.createElement("div"),head=document.createElement("div");
    const added=item.beats.filter(b=>!original().includes(b)).length;
    const removed=original().filter(b=>!item.beats.includes(b)).length;
    head.className="between";
    head.append(text("b","版本 "+item.revision+(item.done?"　已确认":"　草稿")),
      btn("载入此版本",()=>loadVersion(item)));
    box.append(head,text("small",new Date(item.edited).toLocaleString("zh-CN")+
      "　·　新增 "+added+" 个　移除 "+removed+" 个"),text("p",item.note||"无备注"));
    list.append(box);
  }
  $("versions").showModal();
});
$("exportPlan").onclick=$("export").onclick=e=>{if(dirty){e.preventDefault();notify("请先保存本段再导出。","error")}};
const canvas=$("ecg");
function draw(){
  if(!signal||$("workspace").hidden)return;
  const w=canvas.clientWidth,h=canvas.clientHeight,ratio=window.devicePixelRatio||1;
  canvas.width=w*ratio;canvas.height=h*ratio;
  const c=canvas.getContext("2d");c.scale(ratio,ratio);
  if(!task&&waveMode(sort)){
    c.fillStyle="#fff0d4";c.fillRect(viewFor(record.segments[index],sort).peak*w/10,29,w/10,h-50);
  }
  const low=Math.min(...signal),high=Math.max(...signal),mid=(low+high)/2,span=Math.max(1.5,high-low+.25);
  const y=v=>h/2-(v-mid)*(h-78)/span;
  const line=(x1,y1,x2,y2,col)=>{c.strokeStyle=col;c.beginPath();c.moveTo(x1,y1);c.lineTo(x2,y2);c.stroke()};
  for(let i=0;i<=50;i++)line(w*i/50,30,w*i/50,h-22,i%5?"#eef3f5":"#c5d7df");
  const grid=Math.max(.1,Math.ceil(span/5)*.1);
  for(let i=-30;i<=30;i++){
    const v=(Math.round(mid/grid)+i)*grid;
    if(y(v)>30&&y(v)<h-22)line(0,y(v),w,y(v),Math.round(v/grid)%5?"#eef3f5":"#c5d7df");
  }
  canvas.dataset.grid=(grid*5).toFixed(1);
  canvas.onmouseleave();
  c.strokeStyle="#173748";c.lineWidth=1.35;c.beginPath();
  signal.forEach((v,i)=>c.lineTo(i*w/STEP,y(v)));c.stroke();
  c.font="12px Consolas";c.fillStyle="#577080";
  for(let i=0;i<10;i+=w<440?2:1)c.fillText(i+" s",w*i/10+2,h-4);
  c.textAlign="center";c.font="12px sans-serif";
  const mark=(s,v,color,icon)=>{c.fillStyle=color;c.fillText(icon,Math.max(5,Math.min(w-5,(s-index*STEP)*w/STEP)),v)};
  if($("gqrs").checked)record.segments[index].secondary.forEach(s=>mark(s,11,"#6358b0","◆"));
  beats.forEach(s=>mark(s,26,original().includes(s)?"#067568":"#c4571c","▼"));
  canvas.style.cursor=$("edit").checked?"crosshair":"default";
}
const point=e=>Math.min(STEP-1,Math.max(0,Math.round((e.clientX-canvas.getBoundingClientRect().left)*STEP/canvas.clientWidth)));
canvas.onmousemove=e=>{if(signal)$("position").textContent="片内 "+(point(e)/FS).toFixed(3)+" 秒　·　"+signal[point(e)].toFixed(3)+" mV"};
canvas.onmouseleave=()=>{$("position").textContent="每大格 1 秒 × "+canvas.dataset.grid+" mV　·　时间轴高度为模型分数的平方根缩放"};
function replace(next){undo.push(beats);beats=next;changed();draw()}
canvas.onclick=e=>{
  if(!$("edit").checked)return;
  const s=index*STEP+point(e);
  const near=beats.reduce((a,b)=>Math.abs(a-s)<Math.abs(b-s)?a:b,Infinity);
  if(Math.abs(near-s)<=Math.min(36,Math.max(12,8*STEP/canvas.clientWidth)))replace(beats.filter(b=>b!==near));
  else if(beats.length<100)replace([...beats,s].sort((a,b)=>a-b));
};
$("original").onclick=()=>replace([...original()]);
$("undo").onclick=()=>{if(undo.length){beats=undo.pop();changed();draw()}};
$("edit").onchange=$("gqrs").onchange=draw;
window.addEventListener("resize",draw);
// A previous running service can read the new static files before it has the new route.
if(window.location.port){
  request("/api/health").then(info=>{
    if(info.version.startsWith("0.")){
      $("version").textContent="v"+info.version;
      $("neuralLabel").hidden=true;
      $("resultsLink").removeAttribute("href");
      $("resultsLink").textContent="核心结果需打开 v1.0 地址";
    }
    if(/^0\.(?:[0-9]|1[0-5])\./.test(info.version)){
      $("costReplay").removeAttribute("href");
      $("costReplay").textContent="代价敏感排序需打开 v0.16 地址";
      for(const o of $("sort").options)if(costMode(o.value))o.disabled=true;
    }
    if(/^0\.(?:[0-9]|1[0-4])\./.test(info.version)){
      $("rankReplay").removeAttribute("href");
      $("rankReplay").textContent="有限预算排序需打开 v0.15 地址";
      for(const o of $("sort").options)if(rankMode(o.value))o.disabled=true;
    }
    if(/^0\.(?:[0-9]|1[0-3])\./.test(info.version)){
      $("robustReplay").removeAttribute("href");
      $("robustReplay").textContent="鲁棒性实验需打开 v0.14 地址";
      for(const o of $("sort").options)if(pairMode(o.value)||isolated(o.value))o.disabled=true;
    }
    if(/^0\.(?:[0-9]|1[0-2])\./.test(info.version)){
      $("multiReplay").removeAttribute("href");
      $("multiReplay").textContent="多任务实验需打开 v0.13 地址";
      for(const o of $("sort").options)if(multiMode(o.value))o.disabled=true;
    }
    if(/^0\.(?:[0-9]|10|11)\./.test(info.version)){
      $("oodReplay").removeAttribute("href");
      $("oodReplay").textContent="OOD 实验需打开新版服务地址";
    }
    if(/^0\.(?:[0-9]|10)\./.test(info.version)){
      $("deepReplay").removeAttribute("href");
      $("deepReplay").textContent="深度集成需打开新版服务地址";
    }
    if(/^0\.[0-9]\./.test(info.version)){
      $("riskReplay").removeAttribute("href");
      $("riskReplay").textContent="风险实验需重新启动工作台，打开新地址";
    }
    if(/^0\.[0-5]\./.test(info.version))$("adaptiveReplay").href="http://127.0.0.1:8766/adaptive";
  }).catch(()=>{});
}
