"use strict";
// Each row stores the pre-ranked windows with offline outcomes. The policy receives
// only an ordered score list and tie breakers. The evaluator reveals one count per turn.
function nextChoice(states,mode,cap){
  const floor=Math.min(...states.map(r=>r.n));
  const choices=states.map((r,i)=>{
    if(r.n>=(mode==="fixed"?18:cap)||(floor<9&&r.n>floor))return null;
    const {score,tie}=r.ranking[r.n];
    const shape=r.feedback+2;
    let priority=score;
    if(floor>=9){
      if(mode==="rate")priority=(r.feedback+1)/(r.n+1);
      if(mode==="posterior"||mode==="optimistic")
        priority*= (shape+(mode==="optimistic"?Math.sqrt(shape):0))/(r.exposure+2);
    }
    return {i,score,tie,priority};
  });
  const best=choices.filter(Boolean).sort((a,b)=>b.priority-a.priority||a.tie-b.tie||a.i-b.i)[0];
  return {best,choices};
}
function replay(rows,mode,cap,noise){
  const states=rows.map(r=>({n:0,feedback:0,exposure:0,ranking:r.top.map(a=>({score:a[1],tie:a[5]}))}));
  const frames=[];
  let covered=0,feedback=0;
  for(let step=0;step<=rows.length*18;step++){
    const done=step===rows.length*18;
    const {best,choices}=done?{best:null,choices:[]}:nextChoice(states,mode,cap);
    const frame={covered,feedback,best,stats:states.map(({n,feedback,exposure},i)=>({
      n,feedback,exposure,priority:choices[i]?.priority,score:choices[i]?.score
    }))};
    frames.push(frame);
    if(done)break;
    const r=states[best.i];
    const [index,,truth,kept,extra]=rows[best.i].top[r.n];
    const y=(noise==="miss"||noise==="both"?kept:truth)+(noise==="extra"||noise==="both"?extra:0);
    r.n++;r.exposure+=best.score;r.feedback+=y;
    feedback+=y;covered+=truth;
    frame.event={record:rows[best.i].id,index,y};
  }
  return frames;
}

if(typeof module!=="undefined")module.exports={nextChoice,replay};
if(typeof document!=="undefined"){
  const db=JSON.parse(document.getElementById("dataset").textContent);
  const el=id=>document.getElementById(id);
  const labels={posterior:"后验均值",optimistic:"均值加标准差",rate:"历史反馈率",fixed:"平均分配"};
  const plus=x=>x>0?"+"+x:String(x);
  let rows,trial,base,step,limit,timer,all;
  const time=j=>String(Math.floor(j/6)).padStart(2,"0")+":"+String(j%6*10).padStart(2,"0");
  function stop(){clearInterval(timer);timer=null;el("play").textContent="自动播放"}
  function line(series,color,max,style=""){
    const points=series.slice(0,step+1).map((p,i)=>[i*540/limit,124-115*p.covered/max].join(",")).join(" ");
    return '<polyline points="'+points+'" fill="none" stroke="'+color+'" stroke-width="2.7" '+style+'/>';
  }
  function draw(){
    const f=trial[step],b=base[step],d=f.covered-b.covered;
    el("position").value=step;
    el("progress").textContent=step+" / "+limit;
    el("phase").textContent=step===limit?"本批完成":step<limit/2?"每条先看 9 段":"分配剩余名额";
    el("hits").textContent=f.covered;
    el("control").textContent=b.covered;
    el("diff").textContent=plus(d);
    el("diff").className=d<0?"loss":"";
    el("signal").textContent=f.feedback;
    el("back").disabled=step===0;
    el("next").disabled=el("finish").disabled=step===limit;
    if(step===limit)stop();
    const mode=el("policy").value;
    el("records").innerHTML=rows.map((r,i)=>{
      const s=f.stats[i],prev=b.stats[i],chosen=f.best?.i===i;
      const p=s.priority===undefined?"—":s.priority.toFixed(3);
      const mult=(s.feedback+2)/(s.exposure+2);
      const frac=v=>(100*v/Math.min(+el("cap").value,limit-9*(rows.length-1)))+"%";
      return '<tr class="'+(chosen?"active":"")+'"><th>'+r.id+(chosen?'<span>下一段</span>':'')+
        '</th><td><div class="bar"><i style="width:'+frac(s.n)+'"></i></div><div class="bar"><i style="width:'+frac(prev.n)+'"></i></div></td><td>'+
        s.n+' / '+prev.n+'</td><td>'+s.feedback+'</td><td>'+s.exposure.toFixed(1)+'</td><td>'+mult.toFixed(2)+'</td><td>'+p+'</td></tr>';
    }).join("");
    const prev=trial[step-1]?.event;
    el("last").textContent=prev?"刚复核 "+prev.record+" · "+time(prev.index)+"，收到 "+prev.y+" 次反馈。":"尚未查看片段。";
    const best=f.best;
    el("choice").textContent=best?"下一段选 "+rows[best.i].id+"，优先级 "+best.priority.toFixed(3)+"。":"本批已用完全部名额。";
    el("explain").textContent=step<limit/2?"前九轮每条记录各看一段，此时尚不按反馈调整。":
      ({posterior:"下一段优先级 = 原分数 × 后验倍率。倍率 = (2 + 累计反馈) ÷ (2 + 累计预测)。",
        optimistic:"下一段优先级 = 原分数 × (后验倍率 + 一倍后验标准差)。",
        rate:"下一段优先级 = (累计反馈 + 1) ÷ (已看段数 + 1)。",
        fixed:"每条记录各选 18 段。段内顺序按模型分数从高到低排列。"}[mode]);
    const max=Math.max(1,f.covered,b.covered);
    el("plot").innerHTML='<path d="M0 124 H540 M0 66 H540 M0 9 H540 M270 0 V125" stroke="#d7e2e5" stroke-dasharray="4 4"/>'+
      line(base,"#9c5938",max,'stroke-dasharray="5 4"')+line(trial,"#007767",max)+
      '<circle cx="'+(step*540/limit)+'" cy="'+(124-115*f.covered/max)+'" r="4" fill="#007767"/>';
    el("max").textContent=max;
  }
  function seek(v){step=Math.max(0,Math.min(limit,v));draw()}
  function load(){
    stop();
    const name=el("db").value,mode=el("policy").value,cap=+el("cap").value,noise=el("noise").value;
    const groups=db[name];
    all=groups.map(batch=>[replay(batch,mode,cap,noise),replay(batch,"static",cap,noise)]);
    const k=+el("batch").value||0;
    rows=groups[k];[trial,base]=all[k];limit=trial.length-1;
    el("position").max=limit;
    el("label").textContent=labels[mode];
    el("legend").textContent=labels[mode];
    el("batchlist").replaceChildren();
    let a=0,b=0;
    all.forEach(([test,ctrl],i)=>{
      a+=test.at(-1).covered;b+=ctrl.at(-1).covered;
      const gain=test.at(-1).covered-ctrl.at(-1).covered;
      const btn=document.createElement("button");
      btn.textContent="第 "+(i+1)+" 批　"+plus(gain);
      btn.className=(gain<0?"loss ":gain>0?"win ":"")+(k===i?"selected":"");
      btn.onclick=()=>{el("batch").value=i;load()};el("batchlist").append(btn);
    });
    el("total").textContent="全库首轮共 "+groups.length+" 批，"+labels[mode]+"覆盖 "+a+" 次，静态保底覆盖 "+b+" 次，相差 "+plus(a-b)+" 次。";
    seek(limit/2);
  }
  function dataset(index=0){
    el("batch").replaceChildren(...db[el("db").value].map((_,i)=>new Option("第 "+(i+1)+" 批",i)));
    el("batch").value=index;load();
  }
  el("db").onchange=()=>dataset();
  for(const k of ["policy","batch","noise","cap"])el(k).onchange=load;
  el("position").oninput=e=>{stop();seek(+e.target.value)};
  for(const [id,fn] of Object.entries({back:()=>step-1,next:()=>step+1,finish:()=>limit,reset:()=>0}))
    el(id).onclick=()=>{stop();seek(fn())};
  el("play").onclick=()=>{
    if(timer){stop();return}
    if(step===limit)seek(0);
    el("play").textContent="暂停";timer=setInterval(()=>seek(step+1),420);
  };
  dataset(7);
}
