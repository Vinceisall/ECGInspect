const {test}=require("node:test");
const assert=require("node:assert/strict"),fs=require("node:fs"),path=require("node:path"),vm=require("node:vm");
const read=f=>fs.readFileSync(path.join(__dirname,"..",f),"utf8");
test("All 41 four-record replays account for 72 slots under every policy",()=>{
  const html=read("web/results.html"),nodes={};
  for(const m of html.matchAll(/ id="(\w+)"/g))nodes[m[1]]={replaceChildren(...items){this.items=items}};
  const [header,...lines]=read("closing/records.csv").trim().split(/\r?\n/);
  const rows=lines.map(l=>Object.fromEntries(header.split(",").map((h,i)=>[h,l.split(",")[i]])));
  const data={results:JSON.parse(read("closing/results.json")).results,rows};
  nodes.db.value="af";
  vm.runInNewContext(html.split("<script>")[1].split("</script>")[0].replace("/*DATA*/null",JSON.stringify(data)),
      {document:{getElementById:id=>nodes[id]},Option:function(label,value){this.value=value}});
  assert.match(nodes.entries.innerHTML,/101/);
  assert.match(nodes.detail.textContent,/2 条记录减少/);
  assert.match(nodes.detail.textContent,/100 号少 4 次、101 号少 7 次/);
  assert.match(nodes.trade.textContent,/4 条记录多覆盖 13 次，另 10 条少覆盖 250 次，合计少覆盖 237 次/);
  assert.match(nodes.donors.textContent,/48 条记录让出名额，其中 27 条/);
  let total=0;
  for(const db of ["af","st"]){
    nodes.db.value=db;nodes.db.onchange();
    if(db==="st"){
      assert.match(nodes.note.textContent,/区间包含零/);
      assert.match(nodes.donors.textContent,/46 条记录让出名额，其中 16 条/);
      assert.match(nodes.trade.textContent,/1 条记录多覆盖 1 次，其余记录持平/);
    }
    for(const {value} of nodes.batch.items){
      nodes.batch.value=value;nodes.batch.onchange();total++;
      assert.equal(nodes.sum.innerHTML.match(/72 段/g).length,3);
      assert.doesNotMatch(nodes.entries.innerHTML,/NaN|undefined/);
    }
  }
  assert.equal(total,41);
});
