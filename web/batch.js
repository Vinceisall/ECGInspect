"use strict";
const labels={fixed:"固定分配",bounded:"保底分配",free:"自由分配"};
const limits={fixed:"每条固定 18 段",bounded:"每条至少 9 段，至多 36 段",free:"不限制每条的名额"};
let strategy="bounded", lastSingle="105";
function switchPage(batch, fromBatch=null, id=lastSingle){
  if(!batchMode && !$("singleView").hidden && rid) lastSingle=rid;
  batchMode=fromBatch;
  $("singleView").hidden=batch;
  $("batchView").hidden=!batch;
  $("singleTab").setAttribute("aria-pressed",String(!batch && !batchMode));
  $("batchTab").setAttribute("aria-pressed",String(batch || !!batchMode));
  if(batch) renderBatch();
  else{
    $("batchReturn").hidden=!batchMode;
    $("singleStats").hidden=!!batchMode;
    $("example").hidden=!!batchMode;
    for(const k of ["rid","method","budget"]) $(k).closest("label").hidden=!!batchMode;
    if(batchMode) $("batchLabel").textContent="第 "+policy[id].batch+" 批 · "+labels[batchMode]+" · 第一版融合 · 分得 "+policy[id][batchMode].queue.length+" 段";
    loadRecord(id);
  }
  window.scrollTo(0,0);
}

function renderBatch(){
  $("batchCards").replaceChildren();
  for(const row of totals){
    const m=row.policy;
    const card=document.createElement("button");
    card.setAttribute("aria-pressed",String(strategy===m));
    card.innerHTML="<b>"+labels[m]+"</b><strong>"+pct(row.coverage)+"</strong><small>覆盖 "+row.covered+" / "+row.errors+" 次检测错误</small>"+
      '<div class="track"><div style="width:'+pct(row.coverage)+'"></div></div>'+
      "<small>"+limits[m]+"</small><span class='muted'>逐人平均 "+pct(row.macro)+" · "+row.unreviewed+" 条未分配</span>";
    card.onclick=()=>{strategy=m;renderBatch();$("batchCards").children[totals.indexOf(row)].focus({preventScroll:true});};
    $("batchCards").append(card);
  }
  const filter=$("batchFilter").value;
  const ids=Object.keys(policy).filter(id=>filter==="all" || policy[id].batch===Number(filter))
    .sort((a,b)=>policy[b][strategy].queue.length-policy[a][strategy].queue.length || a.localeCompare(b));
  $("detailTitle").textContent=labels[strategy]+" · 逐条对照";
  const table=$("allocation");
  table.replaceChildren();
  let assigned=0, covered=0, errors=0, lost=[],gain=[],zero=[];
  for(const id of ids){
    const item=policy[id],choice=item[strategy], n=choice.queue.length,delta=choice.covered-item.fixed.covered;
    assigned+=n;covered+=choice.covered;errors+=item.errors;
    if(delta<0)lost.push(id);
    if(delta>0)gain.push(id);
    if(!n)zero.push(id);
    const tr=document.createElement("tr");
    tr.innerHTML="<td><b>"+id+"</b></td><td><div class='quota'><div class='track'><div style='width:"+pct(n/72)+"'></div></div>"+n+" 段</div></td>"+
      "<td>"+choice.covered+" / "+item.errors+"</td><td class='"+(delta>0?"gain":delta<0?"loss":"")+"'>"+(delta>0?"+":"")+delta+"</td>";
    const btn=document.createElement("button");
    btn.textContent=!n?"无名额":records[id]?"复核":"精简版无波形";
    btn.disabled=!n || !records[id];
    btn.setAttribute("aria-label","复核记录 "+id);
    btn.onclick=()=>switchPage(false,strategy,id);
    tr.insertCell().append(btn);table.append(tr);
  }
  $("scope").textContent=ids.length+" 条记录，共分配 "+assigned+" 段，覆盖 "+covered+" / "+errors+" 次检测错误。";
  $("batchNote").textContent=strategy==="fixed"?"固定分配作为对照，每条记录均查看 3 分钟波形。":
    "相对固定分配，"+gain.length+" 条记录覆盖次数增加，"+lost.length+" 条下降"+(lost.length?"（"+lost.join("、")+"）":"")+"。"+
    (zero.length?"未分配名额的记录有 "+zero.join("、")+"。":"本页所有记录均分到名额。");
}
$("batchTab").onclick=$("goBack").onclick=()=>switchPage(true);
$("singleTab").onclick=()=>{if(batchMode||$("singleView").hidden)switchPage(false);};
$("batchFilter").onchange=renderBatch;
if (document.body.dataset.start==="batch" || location.hash==="#batch") {
  switchPage(true);
} else {
  loadRecord("105");
}
