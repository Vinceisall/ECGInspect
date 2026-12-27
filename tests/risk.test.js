const {test}=require("node:test"),assert=require("node:assert/strict");
const fs=require("node:fs"),vm=require("node:vm"),path=require("node:path");
function page(){
  const read=name=>fs.readFileSync(path.join(__dirname,"..",name),"utf8");
  const html=read("web/risk.html"),ui=Object.fromEntries([...html.matchAll(/ id="(\w+)"/g)].map(m=>[m[1],{}]));
  const data={summary:JSON.parse(read("risk/summary.json"))};
  for(const key of ["blocks","intervals","changes"]){
    const [header,...rows]=read("risk/"+key+".csv").trim().split(/\r?\n/).map(r=>r.split(","));
    data[key]=rows.map(row=>Object.fromEntries(header.map((k,i)=>[k,row[i]])));
  }
  for(const [id,value] of Object.entries({dataset:"st",threshold:"10",budget:"10",kind:"scaled",filter:"change"}))ui[id].value=value;
  vm.runInNewContext(html.split("<script>")[1].split("</script>")[0].replace("/*DATA*/null",JSON.stringify(data)),
    {document:{getElementById:id=>ui[id]}});
  return ui;
}
test("Replay respects budget and fixed swap audit",()=>{
  const ui=page();
  assert.match(ui.finding.textContent,/少换 85 段/);
  const pairs=ui.changes.innerHTML;
  assert.match(pairs,/s30761/);
  ui.budget.value="5";ui.budget.onchange();
  assert.match(ui.methods.innerHTML,/573/);
  assert.equal(pairs,ui.changes.innerHTML);
  ui.filter.value="no";ui.filter.onchange();
  assert.doesNotMatch(ui.changes.innerHTML,/26:40 \/ 01:30/);
  assert.match(ui.changes.innerHTML,/保留原段/);
});
test("Replay shows misses, abstention and database changes",()=>{
  const ui=page();
  assert.match(ui.performance.textContent,/38 \/ 40/);
  assert.match(ui.triage.textContent,/暂缓，共 7 块/);
  ui.dataset.value="long";ui.dataset.onchange();
  assert.match(ui.performance.textContent,/78 \/ 83/);
  assert.match(ui.bands.innerHTML,/48 – 71/);
  assert.match(ui.triage.textContent,/暂缓，共 11 块/);
  assert.match(ui.matched.textContent,/剩余错判 1 块/);
  ui.threshold.value="5";ui.threshold.oninput();
  assert.match(ui.triage.textContent,/暂缓，共 45 块/);
  assert.match(ui.matched.textContent,/剩余错判 0 块/);
  ui.kind.value="plain";ui.kind.onchange();
  assert.match(ui.performance.textContent,/80 \/ 83/);
  ui.threshold.value="0";ui.threshold.oninput();
  assert.match(ui.triage.textContent,/请输入/);
});
