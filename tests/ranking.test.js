const {test}=require("node:test");
const assert=require("node:assert/strict");
const fs=require("node:fs"),vm=require("node:vm"),path=require("node:path");
const read=n=>fs.readFileSync(path.join(__dirname,"..",n),"utf8");
test("All 96 budget, source and method comparisons reconcile with the published tables",()=>{
  const first=JSON.parse(read("ranking/summary.json")).results;
  Object.assign(first,JSON.parse(read("ranking/overlap.json")).results);
  const data=[first,JSON.parse(read("ranking/later/summary.json")).results];
  const nodes={};
  for(const id of read("web/ranking.html").matchAll(/id="(\w+)"/g))
    nodes[id[1]]={replaceChildren(...options){this.options=options}};
  nodes.example.value="0";nodes.phase.value="0";nodes.db.value="linked";nodes.k.value="18";
  vm.runInNewContext(read("web/ranking.html").split("<script>")[1].split("</script>")[0]
    .replace("/*DATA*/null",JSON.stringify(data)).replace("/*CASES*/null",JSON.stringify(JSON.parse(read("ranking/examples.json")).stages)),{
      document:{getElementById:id=>nodes[id]},Option:function(label,value){this.value=value}
    });
  let n=0;
  for(const phase of [0,1]){
    nodes.phase.value=String(phase);nodes.phase.onchange();
    assert.equal(nodes.method.value,phase?"ftpure":"soft");
    for(const db of ["linked","edb","st","excluded"])for(const k of [9,18,36]){
      nodes.db.value=db;nodes.k.value=String(k);
      for(const {value} of nodes.method.options){
        nodes.method.value=value;nodes.method.onchange();
        const r=data[phase][db][k],m=r.methods[value];
        assert.equal(nodes.hit.textContent,m.hits);
        assert.equal(nodes.coverage.textContent,(100*m.hits/r.events).toFixed(2)+"%");
        assert.equal(Number(nodes.delta.textContent),Number((100*m.paired.delta).toFixed(2)));
        assert.ok(nodes.swaps.textContent.includes("换入段含 "+m.entered+" 次"));
        assert.doesNotMatch(nodes.bars.innerHTML,/undefined|NaN/);n++;
      }
    }
  }
  assert.equal(n,96);
  nodes.k.value="18";nodes.example.value="1";nodes.example.onchange();
  assert.match(nodes.caseNote.textContent,/s30691.+249 变为 236/);
  assert.match(nodes.caseBody.innerHTML,/07:00.+18<\/td><td>31/);
});
