const {test}=require("node:test"),assert=require("node:assert/strict");
const fs=require("node:fs"),vm=require("node:vm"),path=require("node:path");
function app(){
 const read=n=>fs.readFileSync(path.join(__dirname,"..",n),"utf8");
 const html=read("web/ood.html"),ui=Object.fromEntries([...html.matchAll(/ id="(\w+)"/g)].map(m=>[m[1],{}]));
 const [header,...rows]=read("ood/stress.csv").trim().split(/\r?\n/).map(v=>v.split(","));
 const data={summary:JSON.parse(read("ood/summary.json")),follow:JSON.parse(read("ood/followup.json")).results,
   locations:JSON.parse(read("ood/locations.json")).rows,
   stress:rows.map(r=>Object.fromEntries(header.map((k,j)=>[k,r[j]])))};
 for(const [k,v] of Object.entries({db:"st",rule:"spectral",budget:"18",gap:"5",noise:"em",size:"30"}))ui[k].value=v;
 vm.runInNewContext(html.split("<script>")[1].split("</script>")[0].replace("/*DATA*/null",JSON.stringify(data)),
      {document:{getElementById:id=>ui[id]}});
 return ui;
}
test("Replay uses 180 cells and keeps shift controls independent",()=>{
 const ui=app();
 assert.equal(ui.heat.innerHTML.match(/<button/g).length,180);
 assert.match(ui.shifts.innerHTML,/1465 \/ 2400/);
 const first=ui.heat.innerHTML;
 ui.size.value="54";ui.size.onchange();
 assert.notEqual(ui.heat.innerHTML,first);
 ui.heat.onclick({target:{dataset:{index:"179"}}});
 assert.match(ui.where.textContent,/29:50/);
 assert.match(ui.finding.textContent,/-22.64/);
});
test("Compares full-record stress, budget, gap, and replicated study separately",()=>{
 const ui=app();
 assert.equal(ui.illustration.hidden,true);
 assert.match(ui.stress.innerHTML,/0.607/);
 ui.noise.value="ma";ui.noise.onchange();
 assert.match(ui.stress.innerHTML,/0.577/);
 assert.match(ui.models.innerHTML,/36 \/ 37/);
 ui.db.value="long";ui.db.onchange();
 assert.match(ui.scope.textContent,/30 段/);
 ui.gap.value="10";ui.gap.onchange();
 assert.match(ui.scope.textContent,/31 段/);
 ui.budget.value="9";ui.budget.onchange();
 assert.match(ui.ranking.innerHTML,/29.03%/);
});
