// Node 22+. Exercise the shipped UI handlers without a browser, database or network.
const {test}=require("node:test");
const assert=require("node:assert/strict");
const fs=require("node:fs");
const path=require("node:path");
const vm=require("node:vm");
const web=file=>fs.readFileSync(path.join(__dirname,"..","web",file),"utf8");
const script=web("studio.js")+"\n"+web("schedule.js");
const element=()=>({
  children:[],style:{setProperty(k,v){this[k]=v}},dataset:{},classList:{add(){},remove(){}},
  append(...nodes){this.children.push(...nodes)},
  replaceChildren(){this.children=[]},
  setAttribute(){},toggleAttribute(){},querySelector(){return null},
  showModal(){this.open=true},close(){this.open=false},scrollIntoView(){},
  getContext(){return new Proxy({},{get:()=>()=>{}})}
});
const segment=index=>({index,score:1,primary:[index*3600+100],secondary:[],only_x:1,only_g:0,rr_ms:12});
const flush=()=>new Promise(resolve=>setImmediate(resolve));
async function app(search=""){
  const ui=Object.fromEntries([...web("studio.html").matchAll(/ id="(\w+)"/g)].map(m=>[m[1],element()]));
  const calls=[];
  const change={index:0,beats:[130],note:"旧备注",revision:1,done:false,edited:"2026-01-05T00:00:00Z"};
  const latest={...change,beats:[300],note:"新备注",revision:2};
  const data={id:1,name:"trial",original_fs:250,windows:3,seconds:30,segments:[0,1,2].map(segment),states:{0:latest}};
  const list=[1,2].map(id=>({id,windows:3,name:"r"+id,model:"m",done:0,lead:"I"}));
  const schedule={id:1,budget:2,policy:"bounded",rows:list,queue:list.map(r=>({record_id:r.id,index:0,score:1}))};
  const context=vm.createContext({
    URLSearchParams,window:{location:{search},addEventListener(){},scrollTo(){}},document:{getElementById:id=>ui[id],createElement:element},
    FormData,Float32Array,confirm:()=>true,
    fetch:async(url,options)=>{
      calls.push({url,options});
      const result=obj=>Response.json(obj);
      if(url==="/api/records")return result(list);
      if(url==="/api/schedules")return result(options.method==="POST"?{id:1}:[]);
      if(url.startsWith("/api/schedules/1?order="))return result({...schedule,order:url.split("=")[1],switches:1,score_order_switches:1});
      if(url==="/api/schedules/preview")return result({...schedule,token:"preview",model:"m",
        rows:list.map(r=>({...r,remaining:3,fixed:1,bounded:1,free:1})),
        summary:Object.fromEntries(["fixed","bounded","free"].map(k=>[k,{score:2,unassigned:0}]))});
      if(url==="/api/import")return result({id:1,reused:true});
      if(url==="/api/records/1")return result(data);
      if(url==="/api/records/1/isolated-scores")return result({
        rates:[1,2,1].map(n=>[Array.from({length:10},(_,i)=>i===3?n:0),Array(10).fill(0)]),
        prob:[[.12,.2,.2,.48],[.6,.2,.1,.1],[.7,.1,.1,.1]]});
      if(url==="/api/records/1/cost-scores")return result({cost_equal:[3,0,1],cost_linear:[0,3,1],cost_sqrt:[1,0,3],cost_count:[3,2,0],cost_base:[0,3,2],cost_prior:[1,1,0],cost_uniform:[1,2,3],cost_swap:[1,0,3]});
      if(url==="/api/records/1/rank-scores")return result({rank_count:[3,1,0],rank_pair:[1,1,1],rank_soft:[0,3,1],rank_pure:[1,1,2],rank_previous:[0,1,2],rank_ftcount:[0,1,2],rank_ftpure:[0,2,1]});
      if(url==="/api/records/1/robust-scores"){
        const make=(v,k)=>({rates:v.map(n=>[Array.from({length:10},(_,i)=>i===k?n:0),Array(10).fill(0)])});
        return result({both:make([1,3,2],8),joint:make([3,1,2],2)});
      }
      if(url==="/api/records/1/multi-scores")return result({
        rates:[3,1,2].map(n=>[Array.from({length:10},(_,i)=>i===6?n:0),Array(10).fill(0)]),
        prob:[[.5,.2,.2,.1],[.1,.8,.1,0],[.7,.1,.1,.1]]});
      if(url==="/api/records/1/deep-scores")return result({
        bins:[3,2,1].map(n=>[Array.from({length:10},(_,j)=>j===7?n:0),Array(10).fill(0)]),
        low:[true,false,true],guard:[.5,.1,.3],spectral:[5,3,1],band:[2,1,0],distance:[2,4,1],cut:{distance:1.5},
        members:[1,2,3,4,5].map(x=>[x,1,2]),deep:[Math.sqrt(2),0,0],center:[3,1,2],average:[3,2,1],
        joint:[Math.sqrt(2),0,0],head:[0,0,0],interaction:[0,0,0]});
      if(url==="/api/records/1/wave-scores")return result({model:"wave-v1",
        risk:{plans:{10:{order:[0,2,1],accepted:0,k:1,pairs:[{incoming:1,outgoing:0,votes:112,lower:-.04,accepted:false}]}},
          boot:128,bounds:[[1,3],[1,2],[0,2]],interval:null},transfer:{windows:[3,2,1],total:6,anchors:28,rr_ms:750,consistency:.9},calibration:{raw:9,estimate:6,windows:[3,1,2]},
        bins:[3,1,2].map(n=>[Array.from({length:10},(_,i)=>i===4?n:0),Array(10).fill(.1)])});
      if(url==="/api/records/2")return result({...data,id:2,name:"r2",states:{}});
      if(url.endsWith("/export"))return result({...data,changes:[change,{...change,index:1},latest]});
      if(options.method==="PUT")return result({...JSON.parse(options.body),revision:3});
      if(/\/windows\/[012]$/.test(url))return new Response(new ArrayBuffer(14400),{headers:{"Content-Type":"application/octet-stream"}});
      throw Error(url);
    }
  });
  vm.runInContext(script,context);
  await flush();
  return {ui,calls,read:expr=>vm.runInContext(expr,context)};
}
const file=name=>new File(["example"],name);
test("File selection rejects mismatches and submits the correct fields in either order",async()=>{
  const {ui,calls}=await app();
  ui.files.onchange({target:{files:[file("A.hea"),file("B.dat")]}});
  assert.equal(ui.analyze.disabled,true);
  ui.files.onchange({target:{files:[file("A.dat"),file("A.hea")]}});
  assert.equal(ui.analyze.disabled,false);
  ui.analyze.onclick();await flush();
  const form=calls.find(c=>c.url==="/api/import").options.body;
  assert.equal(form.get("header").name,"A.hea");
  assert.equal(form.get("wave").name,"A.dat");
  assert.equal(ui.note.value,"新备注");
  assert.equal(ui.time.textContent,"00:00 – 00:10");
});
test("Drop, history filtering, reload old draft, and save against the latest revision",async()=>{
  const {ui,calls,read}=await app();
  ui.drop.ondrop({preventDefault(){},dataTransfer:{files:[file("A.hea"),file("A.dat")]}});
  ui.analyze.onclick();await flush();
  ui.history.onclick();await flush();
  assert.equal(ui.versions.open,true);
  assert.equal(ui.snapshots.children.length,2);
  ui.snapshots.children[1].children[0].children[1].onclick();
  assert.equal(ui.versions.open,false);
  assert.equal(ui.note.value,"旧备注");
  assert.equal(read("dirty"),true);
  assert.ok(!calls.some(c=>c.options.method==="PUT"));
  ui.draft.onclick();await flush();
  const saved=calls.find(c=>c.options.method==="PUT");
  assert.deepEqual(JSON.parse(saved.options.body),{revision:2,beats:[130],done:false,note:"旧备注"});
  assert.equal(ui.revision.textContent,"版本 3");
  assert.equal(read("dirty"),false);
});
test("Budget rounds up, ties sort by time and confirmed segments are skipped",async()=>{
  const {read}=await app();
  const p=read("plan({windows:11,segments:Array.from({length:11},(_,index)=>({index,score:2})),states:{0:{done:true}}},'score','10%')");
  assert.deepEqual([...p[1]],[0,1]);
  assert.equal(p[2],1);
});
test("Ratio precedes model score, then time resolves residual ties", async()=>{
  const {read}=await app();
  const rows=[segment(0),segment(1),segment(2),segment(3)];
  rows[0].primary=[];rows[0].only_x=0;rows[0].score=100;
  rows[1].primary=[1,2];rows[1].secondary=[1];rows[1].score=9;
  rows[2].primary=[1,2];rows[2].secondary=[1];rows[2].score=10;
  const data=JSON.stringify({segments:rows});
  assert.deepEqual([...read("byMethod("+data+",'ratio')")],[3,1,2,0]);
  assert.deepEqual([...read("byMethod("+data+",'hybrid')")],[3,2,1,0]);
  assert.deepEqual([...read("byMethod("+data+",'score')")],[0,2,1,3]);
  const ids=[...web("studio.html").matchAll(/ id="(\w+)"/g)].map(m=>m[1]);
  assert.equal(ids.length,new Set(ids).size);
});
test("CNN highlights the peak second and reuses cached predictions",async()=>{
  const {ui,read,calls}=await app();
  await read("loadRecord(1)");
  ui.sort.value="cnn";ui.budget.value="10%";ui.sort.onchange();await flush();
  assert.equal(ui.localMap.hidden,false);
  assert.equal(ui.secondBins.children.length,10);
  assert.match(ui.countWindow.textContent,/4.00 → 4.00/);
  ui.calKind.value="power";ui.calKind.onchange();
  assert.match(ui.countWindow.textContent,/4.00 → 3.00/);
  assert.match(ui.countTotal.textContent,/9.00 → 6.00/);
  assert.match(ui.peakSecond.textContent,/00:04.*00:05/);
  assert.equal(ui.score.textContent,"4.000");
  assert.deepEqual([...read("order")],[0,2,1]);
  ui.sort.value="score";ui.sort.onchange();await flush();
  assert.equal(ui.localMap.hidden,true);
  ui.sort.value="cnn";ui.sort.onchange();await flush();
  ui.sort.value="transfer";ui.sort.onchange();await flush();
  assert.equal(ui.transferPanel.hidden,false);
  assert.equal(ui.countPanel.hidden,true);
  assert.match(ui.transferDelta.textContent,/4.000 → 3.000/);
  assert.match(ui.transferContext.textContent,/一致标记 28/);
  ui.sort.value="risk";ui.sort.onchange();await flush();
  assert.equal(ui.transferPanel.hidden,true);
  assert.equal(ui.riskPanel.hidden,false);
  assert.match(ui.riskStatus.textContent,/保留原段 1 对/);
  assert.match(ui.riskBounds.textContent,/1.0000 – 3.0000/);
  assert.match(ui.riskTotal.textContent,/180 段/);
  assert.equal(ui.riskPairs.children.length,1);
  assert.deepEqual([...read("order")],[0,2,1]);
  assert.equal(calls.filter(r=>r.url.endsWith("/wave-scores")).length,1);
});
test("Deep scoring loads once, reorders and restores original second bins",async()=>{
  const {ui,read,calls}=await app();
  await read("loadRecord(1)");
  ui.sort.value="deep";ui.budget.value="10%";ui.sort.onchange();await flush();
  assert.equal(ui.deepPanel.hidden,false);
  assert.equal(ui.deepMembers.children.length,5);
  assert.match(ui.deepNote.textContent,/网络 100.0%/);
  assert.match(ui.peakSecond.textContent,/00:07/);
  assert.deepEqual([...read("order")],[0,1,2]);
  ui.sort.value="center";ui.sort.onchange();await flush();
  assert.deepEqual([...read("order")],[0,2,1]);
  ui.sort.value="average";ui.sort.onchange();await flush();
  assert.equal(ui.score.textContent,"3.000");
  assert.deepEqual([...read("order")],[0,1,2]);
  assert.equal(calls.filter(r=>r.url.endsWith("deep-scores")).length,1);
  ui.sort.value="cnn";ui.sort.onchange();await flush();
  assert.equal(ui.deepPanel.hidden,true);
  assert.match(ui.peakSecond.textContent,/00:04/);
});
test("Isolated classifier uses the frozen count heatmap and independent cache",async()=>{
  const {ui,calls,read}=await app();
  await read("loadRecord(1)");
  ui.budget.value="10%";
  for(const m of ["multi","isoError","isoNoise","multi"]){
    ui.sort.value=m;ui.sort.onchange();await flush();
    if(m==="isoError"){
      assert.deepEqual([...read("queue")],[1]);
      assert.match(ui.peakSecond.textContent,/00:13/);
    }
    if(m==="isoNoise"){
      assert.deepEqual([...read("queue")],[0]);
      assert.match(ui.multiSummary.textContent,/冻结计数网络.*电极运动/);
    }
  }
  assert.doesNotMatch(ui.multiSummary.textContent,/冻结/);
  assert.equal(calls.filter(c=>c.url.endsWith("isolated-scores")).length,1);
});
test("Cost and previous ranking caches and queue comparisons stay separate",async()=>{
  const {ui,read,calls}=await app();
  await read("loadRecord(1)");
  ui.budget.value="10%";
  for(const [m,i] of [["cost_linear",1],["rank_count",0],["cost_swap",2],["cost_equal",0]]){
    ui.sort.value=m;ui.sort.onchange();await flush();
    assert.equal(ui.localMap.hidden,true);
    assert.deepEqual([...read("queue")],[i]);
    if(m==="cost_linear")assert.match(ui.queueComparison.textContent,/等权排序，换入 1/);
    if(m==="cost_swap")assert.match(ui.queueComparison.textContent,/同程计数，换入 1/);
  }
  assert.equal(calls.filter(c=>c.url.endsWith("cost-scores")).length,1);
  assert.equal(calls.filter(c=>c.url.endsWith("rank-scores")).length,1);
});
test("Hard top-k ranks use stable ties, the right control and no count heatmap",async()=>{
  const {ui,calls,read}=await app();
  await read("loadRecord(1)");
  ui.budget.value="10%";
  for(const [m,i] of [["rank_pair",0],["rank_pure",2],["rank_ftpure",1]]){
    ui.sort.value=m;ui.sort.onchange();await flush();
    assert.deepEqual([...read("queue")],[i]);
    assert.equal(ui.localMap.hidden,true);
    assert.equal(ui.modelLabel.textContent,"复核优先分");
  }
  assert.match(ui.queueComparison.textContent,/强计数基线，换入 1 段/);
  assert.equal(calls.filter(c=>c.url.endsWith("rank-scores")).length,1);
});
test("Paired and ordinary models compare ranks and heatmaps without sharing the previous panel",async()=>{
  const {ui,calls,read}=await app();
  await read("loadRecord(1)");
  ui.budget.value="10%";
  for(const m of ["cnn","both","jointBase","multi"]){
    ui.sort.value=m;ui.sort.onchange();await flush();
    if(m==="both"){
      assert.deepEqual([...read("queue")],[1]);
      assert.equal(ui.countPanel.hidden,true);
      assert.equal(ui.pairPanel.hidden,false);
      assert.match(ui.pairChange.textContent,/仅配对与投影/);
      assert.match(ui.peakSecond.textContent,/00:18/);
    }
    if(m==="jointBase"){
      assert.deepEqual([...read("queue")],[0]);
      assert.match(ui.pairChange.textContent,/仅普通联合/);
      assert.match(ui.peakSecond.textContent,/00:02/);
    }
  }
  assert.equal(calls.filter(c=>c.url.endsWith("robust-scores")).length,1);
  assert.equal(ui.pairPanel.hidden,true);
  assert.equal(ui.multiPanel.hidden,false);
});
test("Separate noise and error queues share one inference and restore the old heatmap",async()=>{
  const {ui,read,calls}=await app();
  await read("loadRecord(1)");
  ui.budget.value="100%";
  for(const m of ["cnn","multi","noise"]){
    ui.sort.value=m;ui.sort.onchange();await flush();
    if(m==="multi"){
      assert.deepEqual([...read("queue")],[0,2,1]);
      assert.equal(ui.countPanel.hidden,true);
      assert.match(ui.peakSecond.textContent,/00:06/);
    }
  }
  assert.deepEqual([...read("queue")],[1,0,2]);
  assert.equal(calls.filter(c=>c.url.endsWith("multi-scores")).length,1);
  assert.equal(ui.noiseBars.children.length,4);
  assert.equal(ui.multiPanel.hidden,false);
  ui.sort.value="cnn";ui.sort.onchange();await flush();
  assert.equal(ui.multiPanel.hidden,true);
  assert.equal(ui.countPanel.hidden,false);
});
test("OOD audit keeps low consensus only and handles an empty candidate set",async()=>{
  const {ui,read}=await app();
  await read("loadRecord(1)");
  ui.sort.value="audit";ui.budget.value="100%";ui.sort.onchange();await flush();
  assert.deepEqual([...read("queue")],[0,2]);
  assert.match(ui.oodLabel.textContent,/超出参照范围/);
  assert.equal(ui.oodFill.style.width,"66.66666666666667%");
  assert.match(ui.bandInfo.textContent,/5–15 Hz/);
  assert.deepEqual([...read('plan(record,"guard","100%")[1]')],[0,2]);
  assert.deepEqual([...read('plan(record,"spectral","100%")[1]')],[0,1,2]);
  read("record.ensemble.low.fill(false)");
  assert.deepEqual([...read('plan(record,"audit","10%")[1]')],[]);
  assert.equal(read('plan(record,"audit","10%")[2]'),1);
  assert.deepEqual([...read('plan(record,"distance","100%")[1]')],[1,0,2]);
});
test("Batch selection, preview, task creation and automatic cross-record transition",async()=>{
  const {ui,calls,read}=await app("?view=batch");
  assert.equal(ui.planner.hidden,false);
  ui.selectAll.onclick();
  assert.equal(ui.slots.value,2);
  ui.compare.onclick();await flush();
  assert.equal(ui.comparison.hidden,false);
  assert.equal(ui.allocationRows.children.length,2);
  ui.startSchedule.onclick();await flush();
  assert.equal(ui.count.textContent,"0 / 2 段");
  assert.equal(read("record.id"),1);
  assert.equal(ui.sortLabel.hidden,true);
  ui.done.onclick();await flush();
  assert.equal(read("record.id"),2);
  assert.equal(ui.count.textContent,"1 / 2 段");
  assert.equal(ui.note.value,"");
  assert.equal(calls.find(c=>c.options.method==="PUT").url,"/api/records/1/windows/0");
  ui.done.onclick();await flush();
  assert.equal(ui.count.textContent,"2 / 2 段");
  assert.equal(ui.message.textContent,"批量复核任务已完成。");
});
test("Saved task URL and bulk file matching",async()=>{
  const {ui,read}=await app("?task=1");
  assert.equal(ui.taskBar.hidden,false);
  ui.visitOrder.value="triples";
  ui.visitOrder.onchange();await flush();
  assert.equal(ui.exportPlan.href,"/api/schedules/1/export?order=triples");
  assert.equal(read("pairFiles(['a.hea','b.dat','b.hea','a.dat'].map(name=>({name})))[0]['.dat'].name"),"a.dat");
  assert.throws(()=>read("pairFiles([{name:'a.dat'}])"),/缺少配对/);
  assert.throws(()=>read("pairFiles([{name:'a.hea'},{name:'a.hea'}])"),/重复/);
  assert.throws(()=>read("pairFiles([{name:'a.atr'}])"),/勿包含/);
});
