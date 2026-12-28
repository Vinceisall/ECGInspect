const {test}=require("node:test");
const assert=require("node:assert/strict");
const fs=require("node:fs"),vm=require("node:vm"),path=require("node:path");
const read=f=>fs.readFileSync(path.join(__dirname,"..",f),"utf8");
test("Cost dashboard matches both tables across every method, density and budget",()=>{
  const html=read("web/cost.html");
  const data={allocation:JSON.parse(read("cost/allocation.json")),primary:JSON.parse(read("cost/summary.json")).results,extra:JSON.parse(read("cost/swaps.json")).results,validation:JSON.parse(read("cost/validation.json")).methods};
  const nodes={};
  for(const match of html.matchAll(/id="(\w+)"/g))nodes[match[1]]={replaceChildren(){this.textContent="";this.innerHTML=""}};
  nodes.method.value="linear";nodes.db.value="st";nodes.subset.value="all";nodes.budget.value="18";
  vm.runInNewContext(html.split("<script>")[1].split("</script>")[0].replace("/*DATA*/null",JSON.stringify(data)),{document:{getElementById:id=>nodes[id]}});
  assert.equal(nodes.flag.textContent,"预定主比较");
  let count=0;
  for(const db of ["st","af"])for(const k of ["9","18","36"])for(const g of ["all","dense","other"]){
    nodes.db.value=db;nodes.subset.value=g;nodes.budget.value=k;
    for(const m of ["linear","sqrt","count","base","prior","uniform","swap"]){
      nodes.method.value=m;nodes.method.onchange();
      const extra=["uniform","swap"].includes(m),obj=(extra?data.extra:data.primary)[db][k][g];
      if(!obj){assert.match(nodes.rule.textContent,/没有/);continue}
      const v=obj.methods[m],b=obj.methods[extra?"count":"equal"];
      assert.ok(nodes.allocation.textContent.includes(String(data.allocation.results[db].slots)));
      assert.equal(nodes.events.textContent,obj.events);
      assert.equal(nodes.hits.textContent,v.hits);
      assert.equal(Number(nodes.gain.textContent),v.hits-b.hits);
      if(v.paired.delta!=null)assert.equal(nodes.delta.textContent,(100*v.paired.delta).toFixed(2));
      assert.equal(Object.values(v.paired.clusters).reduce((a,[n])=>a+n,0),v.hits-b.hits);
      assert.doesNotMatch(nodes.bars.innerHTML+nodes.rows.innerHTML+nodes.leave.textContent,/NaN|undefined|Infinity/);
      count++;
    }
  }
  assert.equal(count,126);
});
