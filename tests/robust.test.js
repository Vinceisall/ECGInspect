const {test}=require("node:test");
const assert=require("node:assert/strict");
const fs=require("node:fs"),path=require("node:path"),vm=require("node:vm");
const read=p=>fs.readFileSync(path.join(__dirname,"..",p),"utf8");
const load=p=>JSON.parse(read("robust/"+p+".json"));
const html=read("web/robust.html");
function run(cases){
 const grad={};
 for(const m of ["joint","both","project","pair"]){
  const log=load("log-"+m+"-7411");
  grad[m]=[log.epochs[0].layers,...log.epochs.map(e=>e.layers)];
 }
 const data={isolation:load('isolation'),results:load("summary").results,normalized:load("distance").results,grad,cases};
 const el=()=>({value:0,children:[],style:{},append(...xs){this.children.push(...xs)},replaceChildren(){this.children=[]},
   getContext(){return new Proxy({},{get:()=>()=>{}})}});
 const ui=Object.fromEntries([...html.matchAll(/ id="(\w+)"/g)].map(m=>[m[1],el()]));
 ui.scene.value="db0";ui.method.value="both";ui.db.value="all";ui.slots.value="1";
 const document={getElementById:k=>ui[k],createElement:el};
 vm.runInNewContext(html.split("<script>")[1].split("</script>")[0].replace("/*DATA*/null",JSON.stringify(data)),{document});
 return ui;
}
test("All 36 external comparisons use their own cohort, dose and review budget",()=>{
 const ui=run(),results=load("summary").results;
 for(const db of ["all","edb","st"])for(const scene of ["original","db0","db6","db12"])for(const i of [0,1,2]){
  ui.db.value=db;ui.scene.value=scene;ui.slots.value=i;ui.scene.onchange();
  assert.equal(ui.effectPanel.hidden,i!==1);
  assert.equal(ui.reps.hidden,scene==="original");
  assert.equal(ui.rows.children[4].children[3].textContent,results[db][scene].metrics.both.events[i]);
  assert.equal(ui.forest.children.length,4);
  assert.doesNotMatch(ui.detail.textContent,/NaN|undefined/);
 }
});
test("Layer diagnostics follow arm and epoch",()=>{
 const ui=run();
 ui.epoch.value=8;ui.method.value="project";ui.method.onchange();
 assert.equal(ui.layers.children.length,5);
 assert.equal(ui.layers.children[3].children[3].textContent,0);
 ui.method.value="pair";ui.epoch.onchange();
 assert.ok(ui.layers.children[1].children[3].textContent>0);
});
test("Four local traces share a time origin",()=>{
 const row={record:"demo",at:3620,kind:2,key:"miss",ref:[1.3],traces:{}};
 for(const k of ["original","db0","db6","db12"])row.traces[k]={x:[0,1],rank:[10,11],actual:1,marks:[1.35]};
 const ui=run([row]);
 assert.equal(ui.cases.hidden,false);
 assert.match(ui.caseTitle.textContent,/60 分 20 秒/);
});
