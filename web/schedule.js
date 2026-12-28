"use strict";
const policyNames={fixed:"固定分配",bounded:"保底分配",free:"自由分配",protected:"保护分配"};
const selectedIds=new Set();
let available=[],preview=null,policy="bounded",percentage=10;
const postJSON=(url,body)=>request(url,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)});
const remaining=row=>row.windows-row.done;
const duration=n=>Math.floor(n/6)+" 分 "+(n%6*10)+" 秒";
const chosenRows=()=>available.filter(r=>selectedIds.has(r.id));
const invalidate=()=>{preview=null;$("comparison").hidden=true};
const startPlanning=()=>{if(mayLeave())run(()=>planning())};
$("scheduleLink").onclick=$("scheduleNav").onclick=$("backPlans").onclick=startPlanning;
$("reloadPlans").onclick=()=>run(()=>planning());
async function planning(ids=null){
  const [rows,plans]=await Promise.all([request("/api/records"),request("/api/schedules")]);
  available=rows;
  if(!ids)$("importInfo").hidden=true;
  if(ids){selectedIds.clear();ids.forEach(id=>selectedIds.add(id))}
  for(const id of selectedIds)if(!rows.some(r=>r.id===id&&remaining(r)))selectedIds.delete(id);
  dirty=false;page(false,true);
  renderCandidates();renderPlans(plans);
  if(ids&&selectedIds.size>=2)await calculate();
}
function renderCandidates(){
  const box=$("candidates");box.replaceChildren();
  if(!available.length)box.append(text("p","暂无记录。可导入本地文件或体验公开样例。"));
  for(const row of available){
    const label=document.createElement("label"),input=document.createElement("input");
    input.type="checkbox";input.checked=selectedIds.has(row.id);input.disabled=!remaining(row);
    input.onchange=()=>{
      if(input.checked)selectedIds.add(row.id);else selectedIds.delete(row.id);
      updateBudget();
    };
    label.append(input,text("b",row.name+" · "+row.lead),text("small",row.known?"训练样例":"本地导入"),
      text("span",remaining(row)+" 段"));
    box.append(label);
  }
  updateBudget();
}
$("selectAll").onclick=()=>{
  const candidates=available.filter(remaining);
  const all=selectedIds.size===candidates.length;
  selectedIds.clear();
  if(!all)candidates.slice(0,48).forEach(r=>selectedIds.add(r.id));
  renderCandidates();
};
for(const n of [5,10,20,30]){
  const b=btn(n+"%",()=>{percentage=n;updateBudget()});b.className="compact";b.value=n;
  $("presets").append(b);
}
$("slots").oninput=()=>{percentage=null;updateBudget()};
function updateBudget(){
  invalidate();
  const rows=chosenRows(),count=rows.length,total=rows.reduce((n,r)=>n+remaining(r),0);
  $("selectAll").textContent=count&&count===available.filter(remaining).length?"清空":available.filter(remaining).length>48?"前 48 条":"全选";
  $("selection").textContent=count+" 条 · "+total+" 段";
  for(const b of $("presets").children)b.setAttribute("aria-pressed",String(+b.value===percentage));
  const field=$("slots");field.min=Math.max(2,count);field.max=total;
  if(percentage)field.value=total?Math.max(count,Math.ceil(total*percentage/100)):"";
  const n=Number(field.value);
  let reason="";
  if(count<2||count>48)reason="请选择 2 至 48 条仍有待复核片段的记录。";
  else if(new Set(rows.map(r=>r.model)).size>1)reason="请选用同一模型版本的记录。";
  else if(!Number.isInteger(n)||n<count||n>total)reason="请输入 "+count+" 至 "+total+" 之间的整数。";
  $("duration").textContent=Number.isInteger(n)&&n>0&&n<=total?duration(n):"";
  $("range").textContent=reason||"可选 "+count+"–"+total+" 段。预算按波形时长计算，不代表实际操作耗时。";
  $("compare").disabled=!!reason;
}
function pairFiles(files){
  const pairs=new Map();
  for(const file of files){
    const type=file.name.slice(-4),name=file.name.slice(0,-4);
    if(![".dat",".hea"].includes(type)||!name)throw Error("只选择同名的 .hea 和 .dat 文件，勿包含 .atr。");
    if(!pairs.has(name))pairs.set(name,{name});
    const pair=pairs.get(name);
    if(pair[type])throw Error("重复文件 "+file.name);
    pair[type]=file;
  }
  for(const p of pairs.values())if(!p[".hea"]||!p[".dat"])throw Error(p.name+" 缺少配对文件。");
  if(!pairs.size||pairs.size>48)throw Error("每次可导入 1 至 48 对文件。");
  return [...pairs.values()];
}
$("importPairs").onclick=()=>$("multiFiles").click();
$("multiFiles").onchange=e=>{
  const files=[...e.target.files];e.target.value="";
  if(files.length)run(()=>ingestGroup(pairFiles(files)));
};
$("demoGroup").onclick=()=>run(()=>ingestGroup(["104","105","108"].map(name=>({name,sample:true}))));
async function ingestGroup(pairs){
  const ids=[],errors=[];let reused=0;
  $("importInfo").hidden=true;
  for(const p of pairs){
    notify("正在分析 "+p.name+"　"+(ids.length+errors.length+1)+" / "+pairs.length,"busy");
    try{
      const options={method:"POST"};
      if(!p.sample){
        const body=new FormData();
        body.append("header",p[".hea"]);body.append("wave",p[".dat"]);options.body=body;
      }
      const result=await request(p.sample?"/api/sample/"+p.name:"/api/import",options);
      ids.push(result.id);if(result.reused)reused++;
    }catch(e){errors.push(p.name+" · "+e.message)}
  }
  $("importInfo").hidden=false;
  $("importInfo").textContent="新增 "+(ids.length-reused)+" 条，复用 "+reused+" 条，失败 "+errors.length+" 条。"+errors.join(" ｜ ");
  percentage=10;
  await planning([...new Set(ids)]);
}
$("neural").onchange=()=>{
  invalidate();
  $("neuralHint").hidden=!$("neural").checked;
  $("compare").textContent=$("neural").checked?"比较四种方案":"比较三种方案";
  if(policy==="protected")policy="bounded";
};
const planSpec=()=>({ids:[...selectedIds],budget:Number($("slots").value),...($("neural").checked?{neural:true}:{})});
$("compare").onclick=()=>run(calculate,$("neural").checked?"正在计算各条记录的复核分数…":"");
async function calculate(){
  invalidate();
  const spec=planSpec(),result=await postJSON("/api/schedules/preview",spec);
  if(JSON.stringify(spec)!==JSON.stringify(planSpec()))return;
  preview=result;
  $("comparison").hidden=false;
  $("summary").textContent=preview.budget+" 段 · "+duration(preview.budget)+" · "+preview.model;
  const body=$("allocationRows");body.replaceChildren();
  const keys=Object.keys(policyNames).filter(k=>preview.summary[k]);
  $("protectedCol").hidden=!preview.summary.protected;
  $("policies").className=preview.summary.protected?"four":"";
  if(!keys.includes(policy))policy="bounded";
  const max=Math.max(...preview.rows.flatMap(r=>keys.map(k=>r[k])));
  for(const r of preview.rows){
    const tr=document.createElement("tr");
    tr.append(text("th",r.name),text("td",r.remaining));
    for(const k of keys){
      const td=document.createElement("td"),bar=document.createElement("i");
      bar.style.width=(100*r[k]/max)+"%";
      td.append(bar,text("b",r[k]+" 段"));
      td.className=k;
      if(k==="bounded")td.title="本条范围 "+r.low+" 至 "+r.high+" 段";
      if(k==="protected")td.title="最低保留 "+r.protected_low+" 段，实际让出分数 "+r.donated_score.toFixed(4);
      tr.append(td);
    }
    body.append(tr);
  }
  $("policies").replaceChildren();
  for(const k of keys){
    const s=preview.summary[k],b=btn("",()=>choosePolicy(k));
    b.value=k;b.append(text("b",policyNames[k]),text("span","分数之和 "+s.score.toFixed(2)),
       text("small",s.unassigned+" 条记录未分到片段"));
    $("policies").append(b);
  }
  choosePolicy(policy);
}
function choosePolicy(k){
  policy=k;
  for(const b of $("policies").children)b.setAttribute("aria-pressed",String(b.value===k));
  $("allocation").dataset.policy=k;
  $("policyHint").textContent={
    fixed:"按剩余段数比例分配，每条至少 1 段，再分别选择各条的高分片段。",
    bounded:"每条至少取固定名额的一半（向下取整，最少 1 段），至多取两倍。剩余名额按全批分数分配。",
    protected:"在保底范围内，只允许从原固定队列末尾让出累计预测分数不超过 0.05 的片段。仅约束模型分数，实际错误覆盖仍可能下降。",
    free:"全批直接选择最高分片段，低分记录可能完全没有入选片段。"
  }[k];
}
$("startSchedule").onclick=()=>run(async()=>{
  const saved=await postJSON("/api/schedules",{...planSpec(),policy,token:preview.token});
  await openSchedule(saved.id);
});
function renderPlans(plans){
  const list=$("savedPlans");list.replaceChildren();
  if(!plans.length){const p=text("p","保存任务后，可在这里继续复核。");p.className="empty";list.append(p)}
  for(const p of plans){
    const box=document.createElement("div"),info=document.createElement("div");
    box.className="record";
    info.append(text("b","任务 #"+p.id+" · "+policyNames[p.policy]+" · "+p.rows.length+" 条"),
      text("small",new Date(p.created).toLocaleString("zh-CN")+"　/　"+p.rows.map(r=>r.name).join("、")));
    const link=text("a","导出任务");link.className="btn";link.href="/api/schedules/"+p.id+"/export";link.download="";
    box.append(info,text("span",p.done+" / "+p.budget+" 段已确认"),link,
      btn(p.done===p.budget?"查看任务":"继续复核　→",()=>run(()=>openSchedule(p.id))));
    list.append(box);
  }
}
const isCurrent=item=>item.record_id===record.id&&item.index===index;
async function openSchedule(id,mode=task?.id===id?task.order:"score"){
  const data=await request("/api/schedules/"+id+"?order="+mode);
  await openItem(data,data.queue.find(i=>!i.done)??data.queue[0]);
}
$("visitOrder").onchange=()=>{
  const mode=$("visitOrder").value;
  $("visitOrder").value=task.order;
  if(mayLeave())run(()=>openSchedule(task.id,mode));
};
function syncQueue(){
  for(const item of task.queue)if(item.record_id===record.id){
    const saved=state(item.index);
    item.done=!!saved?.done;item.draft=!!saved&&!saved.done;
  }
}
async function openItem(data,item){
  const path="/api/records/"+item.record_id;
  const [next,wave]=await Promise.all([request(path),request(path+"/windows/"+item.index)]);
  if(data.priorities){
    for(const row of next.segments)row.score=data.priorities[next.id][row.index];
  }
  task=data;record=next;syncQueue();
  const own=data.queue.filter(i=>i.record_id===next.id).map(i=>i.index);
  $("exportPlan").href="/api/schedules/"+data.id+"/export?order="+data.order;
  $("visitOrder").value=data.order;
  $("switchInfo").textContent="按完整队列依次查看，需切换记录 "+data.switches+" 次（按分数逐段查看为 "+data.score_order_switches+" 次）。切换顺序不改变入选片段。";
  $("taskTitle").textContent="任务 #"+data.id+" · "+policyNames[data.policy]+" · "+data.rows.length+" 条记录 · "+duration(data.budget);
  displayRecord(next,byMethod(next,"score"),own,item.index,wave);
}
const pageSize=40;
function renderTaskQueue(pageIndex){
  const all=task.queue,completed=all.filter(i=>i.done).length;
  $("progress").max=all.length;$("progress").value=completed;
  $("count").textContent=completed+" / "+all.length+" 段";$("col").textContent="模型分数";
  const pos=all.findIndex(isCurrent);
  const p=pageIndex??Math.floor(Math.max(pos,0)/pageSize);
  const pages=Math.ceil(all.length/pageSize);
  $("pageNav").hidden=pages===1;
  $("earlier").disabled=p===0;$("later").disabled=p===pages-1;
  $("earlier").onclick=()=>renderTaskQueue(p-1);$("later").onclick=()=>renderTaskQueue(p+1);
  $("pageNumber").textContent=(p+1)+" / "+pages;
  $("queue").replaceChildren();$("queue").scrollTop=0;
  for(const item of all.slice(p*pageSize,(p+1)*pageSize)){
    const name=task.rows.find(r=>r.id===item.record_id).name;
    const b=btn("",()=>{if(!isCurrent(item)&&mayLeave())run(()=>openItem(task,item))});
    b.className="entry scheduled";b.toggleAttribute("aria-current",isCurrent(item));b.title=name;
    const info=document.createElement("div");
    info.append(text("small",name),text("b",clock(item.index*10)));
    b.append(info,text("em",item.done?"已确认":item.draft?"草稿":""),text("span",item.score.toFixed(3)));
    $("queue").append(b);
  }
  scrollToCurrent();
}

async function initialPage(){
  const query=new URLSearchParams(window.location.search);
  const sid=query.get("task");
  if(query.get("view")==="batch"||sid){
    await planning();
    if(sid&&/^[1-9]\d{0,9}$/.test(sid))await openSchedule(Number(sid));
  }else await library();
}
run(initialPage);
