const {test}=require("node:test"),assert=require("node:assert/strict");
const fs=require("node:fs"),vm=require("node:vm"),path=require("node:path");
function page(){
  const read=k=>fs.readFileSync(path.join(__dirname,"..",k),"utf8");
  const html=read("web/deep.html"),ui=Object.fromEntries([...html.matchAll(/ id="(\w+)"/g)].map(m=>[m[1],{}]));
  const data={summary:JSON.parse(read("deep/summary.json")),audit:JSON.parse(read("deep/sensitivity.json")).report};
  for(const name of ["misses","selections","sensitivity","blocks"]){
    const [header,...rows]=read("deep/"+name+".csv").trim().split(/\r?\n/).map(r=>r.split(","));
    data[name]=rows.map(row=>Object.fromEntries(header.map((k,i)=>[k,row[i]])));
  }
  ui.db.value="st";ui.budget.value=ui.limit.value="10";
  vm.runInNewContext(html.split("<script>")[1].split("</script>")[0].replace("/*DATA*/null",JSON.stringify(data)),
    {document:{getElementById:id=>ui[id]}});
  return ui;
}
test("Deep replay separates primary and sensitivity controls",()=>{
  const ui=page();
  assert.match(ui.main.textContent,/\+1.30/);
  assert.match(ui.legend.innerHTML,/72.91%/);
  assert.match(ui.caseSummary.textContent,/s20621/);
  const primary=ui.main.textContent;
  ui.limit.value="3";ui.limit.onchange();
  assert.match(ui.eligible.textContent,/14354/);
  assert.equal(ui.main.textContent,primary);
  ui.budget.value="20";ui.budget.onchange();
  assert.match(ui.scores.innerHTML,/77.52%/);
  assert.match(ui.caseSummary.textContent,/s20621/);
});
test("Deep replay matches long recordings and case selection",()=>{
  const ui=page();ui.db.value="long";ui.db.onchange();
  assert.match(ui.scope.textContent,/73 块/);
  assert.match(ui.main.textContent,/-1.40/);
  assert.match(ui.gap.textContent,/8.58/);
  assert.match(ui.caseSummary.textContent,/14046/);
  const saved=ui.caseSummary.textContent;
  ui.case.value="1";ui.case.onchange();
  assert.notEqual(ui.caseSummary.textContent,saved);
});
