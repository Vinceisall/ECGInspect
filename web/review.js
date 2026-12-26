"use strict";
const $ = id => document.getElementById(id);
const {fs, step, windows, records, metrics, policy, totals} = JSON.parse($("payload").textContent);
const names = {fusion:"第一版融合",direction:"分歧方向模型",extended:"完整候选模型",ratio:"分歧比例",ratio_local:"分歧同分再排序",disagreement:"分歧次数",rr:"心搏间隔偏差",random:"随机抽查"};
let batchMode=null;
const activeScores=()=>batchMode?r.batchScore:r.scores[$("method").value];
const time = s => [Math.floor(s/60),s%60].map(v=>String(v).padStart(2,"0")).join(":");
const pct = x => (100*x).toFixed(2)+"%";
const canvas=$("wave");
let rid, r, signal, index, queue, order, edits, undo=[], storageOK=true;
const memory={};
const key = () => "ecginspect-v1-"+rid;
const budget = () => parseInt($("budget").value,10);
const slice = (arr,i) => arr.filter(v=>v>=step*i && v<step*(i+1));
const original = i => slice(r.p,i);
const current = i => edits[i]?.beats ?? original(i);
const dirty = () => JSON.stringify(current(index))!==JSON.stringify(original(index));
function loadRecord(id) {
  $("rid").value=rid=id;
  r=records[id];
  signal=new Int16Array(Uint8Array.from(atob(r.signal),c=>c.charCodeAt(0)).buffer);
  try { edits=memory[id] ?? JSON.parse(localStorage.getItem(key()) || "{}"); }
  catch { edits=memory[id] ?? {}; storageOK=false; }
  $("meta").textContent="记录 "+id+"　/　"+r.lead+" 导联　/　360 Hz　/　30 分钟";
  rebuild();
}
function selectWindow(i) {
  index=Math.max(0,Math.min(windows-1,i));
  undo=[];
  $("reference").checked=false;
  $("edit").checked=false;
  render();
}
function rebuild() {
  if(batchMode){
    order=policy[rid].order;
    queue=policy[rid][batchMode].queue;
    selectWindow(queue[0]??order[0]);
    return;
  }
  const scores=r.scores[$("method").value];
  order=Array.from({length:windows},(_,i)=>i).sort((a,b)=>scores[b]-scores[a] || a-b);
  queue=order.slice(0,windows*budget()/100);
  selectWindow(queue[0]);
  $("bars").innerHTML=Object.keys(names).map(m=>{
    const row=metrics.find(v=>Number(v.budget)===budget() && v.method===m);
    const p=pct(row.coverage);
    return '<div class="metric"><span>'+names[m]+'</span><div class="track"><div style="width:'+p+'"></div></div><b>'+p+'</b></div>';
  }).join("");
  const bound=metrics.find(v=>Number(v.budget)===budget()&&v.method==="fusion");
  $("explain").textContent="每条选 "+queue.length+" 段（"+budget()+"%）时，即使预知所有标注，最多能覆盖 "+bound.ceiling+" / 949 次错误（"+pct(bound.ceiling_rate)+"）。并列分数在统计中取随机抽选的期望，演示队列按时间打破并列。";
}
function save() {
  memory[rid]=edits;
  try { localStorage.setItem(key(),JSON.stringify(edits)); }
  catch {storageOK=false;}
}
function replace(beats) {
  undo.push(edits[index]);
  edits[index]={beats,done:false};
  save();render();
}
function audit() {
  const start=index*step, end=start+step;
  const p=r.p.filter(s=>s>=windows*step);
  for(let i=0;i<windows;i++) p.push(...current(i));
  p.sort((a,b)=>a-b);
  const missed=[],extra=[];
  let a=0,b=0;
  while(a<r.ref.length || b<p.length) {
    const left=r.ref[a] ?? Infinity, right=p[b] ?? Infinity;
    if(left<right-54){missed.push(left);a++;}
    else if(right<left-54){extra.push(right);b++;}
    else{a++;b++;}
  }
  const within=arr=>arr.filter(x=>x>=start && x<end);
  return [within(missed),within(extra)];
}
function draw() {
  const w=canvas.clientWidth,h=canvas.clientHeight;
  const ratio=window.devicePixelRatio || 1;
  canvas.width=w*ratio;canvas.height=h*ratio;
  const c=canvas.getContext("2d");
  c.scale(ratio,ratio);
  const data=signal.subarray(index*step,(index+1)*step);
  const low=Math.min(...data),high=Math.max(...data);
  const mid=(low+high)/2, span=Math.max(1500,high-low+250);
  const y=v=>h/2-(v-mid)*(h-80)/span, x=s=>(s/step-index)*w;
  const line=(x1,y1,x2,y2,col)=>{c.strokeStyle=col;c.beginPath();c.moveTo(x1,y1);c.lineTo(x2,y2);c.stroke();};
  for(let i=0;i<=50;i++) line(w*i/50,28,w*i/50,h-28,i%5?"#edf2f4":"#cedee4");
  for(let v=Math.floor((mid-span/2)/100)*100; v<=mid+span/2; v+=100)
    line(0,y(v),w,y(v),v%500?"#edf2f4":"#d5e2e7");
  c.lineWidth=1.3;c.strokeStyle="#193e51";c.beginPath();
  data.forEach((v,i)=>c.lineTo(i*w/step,y(v)));c.stroke();
  c.font="12px Consolas,monospace";c.fillStyle="#627b88";
  for(let i=0;i<10;i+=w<520?2:1)c.fillText(i+" s",i*w/10+2,h-3);
  const show=$("reference").checked;
  const [missing,extra]=show?audit():[[],[]];
  function marker(s,row,style,symbol) {
    c.fillStyle=style;c.font="12px sans-serif";c.textAlign="center";
    c.fillText(symbol,Math.max(5,Math.min(w-5,x(s))),row);
  }
  if($("secondary").checked) slice(r.q,index).forEach(s=>marker(s,11,"#5965b6","◆"));
  current(index).forEach(s=>marker(s,26,extra.includes(s)?"#c83742":"#087970",extra.includes(s)?"✕":"▼"));
  if(show) slice(r.ref,index).forEach(s=>marker(s,h-17,missing.includes(s)?"#c83742":"#bd5815",missing.includes(s)?"●":"▲"));
  $("caption").textContent=show?"当前标记对照专家 · 漏检 "+missing.length+"（红点）　误检 "+extra.length+"（红叉）":"横轴 1 秒 / 大格　·　纵轴 0.5 mV / 大格";
  canvas.classList.toggle("edit",$("edit").checked);
}
function render(){
  $("queue").replaceChildren();
  queue.forEach((i,k)=>{
    const btn=document.createElement("button");
    btn.className="item"+(i===index?" active":"");
    btn.innerHTML="<span>"+String(k+1).padStart(2,"0")+"</span><b>"+time(i*10)+"</b><i>"+(edits[i]?.done?"已完成":edits[i]?"待确认":"待复核")+"</i>";
    btn.onclick=()=>selectWindow(i);$("queue").append(btn);
  });
  const active=$("queue").querySelector(".active");
  if(active){
    const parent=$("queue"), top=active.getBoundingClientRect().top-parent.getBoundingClientRect().top;
    if(top<0 || top+active.offsetHeight>parent.clientHeight)parent.scrollTop+=top-parent.clientHeight/2;
  }
  $("progress").textContent=queue.filter(i=>edits[i]?.done).length+" / "+queue.length+" 段";
  $("queueInfo").textContent=(batchMode?"批量分配":names[$("method").value])+" · 每段 10 秒";
  $("time").textContent=time(index*10)+" – "+time(index*10+10);
  $("rank").textContent="第 "+(order.indexOf(index)+1)+" / 180 位　"+(queue.includes(index)?"队列内":"队列外");
  $("prev").disabled=index===0;$("next").disabled=index===windows-1;
  $("rr").textContent=Math.round(r.scores.rr[index]*1000)+" ms";
  $("diff").textContent=r.scores.x_only[index]+" / "+r.scores.g_only[index]+" 次";
  $("beats").textContent=current(index).length+" 个"+(dirty()?" · 已修改":"");
  $("undo").disabled=!undo.length;
  $("restore").disabled=!dirty();
  $("done").textContent=edits[index]?.done?"重新打开此段":"完成并查看下一段";
  $("guide").className=storageOK?"":"warn";
  $("guide").textContent=($("edit").checked?"点击波形添加标记，点击原标记附近删除。":"勾选修改标记后可增删心搏。")+(storageOK?"进度保存在当前浏览器。":"浏览器不允许持久保存，请及时导出。");
  const scores=activeScores(), max=Math.max(...scores);
  $("timeline").innerHTML=scores.map((v,i)=>'<i class="'+(i===index?"now":queue.includes(i)?"selected":"")+'" style="height:'+Math.max(8,100*Math.sqrt(v/(max||1)))+'%"></i>').join("");
  draw();
}
$("timeline").onclick=e=>{
  const rect=$("timeline").getBoundingClientRect();
  selectWindow(Math.floor(windows*(e.clientX-rect.left)/rect.width));
};
canvas.onclick=e=>{
  if(!$("edit").checked)return;
  const box=canvas.getBoundingClientRect();
  const sample=index*step+Math.min(step-1,Math.max(0,Math.round(step*(e.clientX-box.left)/box.width)));
  const beats=[...current(index)];
  const near=beats.reduce((a,b)=>Math.abs(sample-b)<Math.abs(sample-a)?b:a,Infinity);
  if(Math.abs(sample-near)<=Math.min(36,Math.max(14,step*8/box.width)))beats.splice(beats.indexOf(near),1);
  else beats.push(sample);
  replace(beats.sort((a,b)=>a-b));
};
$("undo").onclick=()=>{
  if(!undo.length)return;
  const last=undo.pop();
  if(last)edits[index]=last;else delete edits[index];
  save();render();
};
$("restore").onclick=()=>replace(original(index));
$("done").onclick=()=>{
  const done=!edits[index]?.done;
  edits[index]={beats:current(index),done};save();
  const next=queue.find(i=>!edits[i]?.done);
  if(done && next!==undefined)selectWindow(next);else render();
};
$("download").onclick=()=>{
  const data={source:"MIT-BIH Arrhythmia Database 1.0.0",record:rid,fs,window_samples:step,
    sample_index:"zero-based absolute",method:batchMode?"fusion":$("method").value,
    mode:batchMode?"batch":"single",policy:batchMode,batch:batchMode?policy[rid].batch:null,
    budget:batchMode?null:budget(),selected_windows:queue.length,queue,
    reviews:Object.entries(edits).map(([i,v])=>({start_s:+i*10,before:original(+i),after:v.beats,done:v.done}))};
  const link=document.createElement("a");
  link.href=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:"application/json"}));
  link.download="review-"+rid+".json";link.click();setTimeout(()=>URL.revokeObjectURL(link.href),2000);
};
$("example").onclick=()=>{loadRecord("105");selectWindow(102);$("reference").checked=true;draw();};
$("prev").onclick=()=>selectWindow(index-1);
$("next").onclick=()=>selectWindow(index+1);
$("method").onchange=$("budget").onchange=rebuild;
$("reference").onchange=$("secondary").onchange=draw;
$("edit").onchange=render;
$("rid").onchange=e=>loadRecord(e.target.value);
Object.keys(records).forEach(id=>$("rid").add(new Option(id,id)));
window.addEventListener("resize",draw);
