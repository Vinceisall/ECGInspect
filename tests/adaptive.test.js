const {test}=require("node:test");
const assert=require("node:assert/strict");
const fs=require("node:fs");
const path=require("node:path");
const {replay}=require("../web/adaptive.js");
const modes=["fixed","static","rate","posterior","optimistic"];
for(const dataset of ["incart","mitdb","svdb"]){
  const read=file=>fs.readFileSync(path.join(__dirname,"../adaptive",dataset,file),"utf8");
  const groups=JSON.parse(read("demo.json"));
  test(dataset+" browser agrees with every first-seed Python comparison",()=>{
    for(const row of read("rounds.csv").trim().split(/\r?\n/).slice(1,9)){
      const [,cap,noise,selected,,...total]=row.split(",");
      for(const [k,m] of modes.entries()){
        let count=0,hits=0;
        groups.forEach(g=>{
          const frames=replay(g,m,Number(cap),noise);
          const last=frames.at(-1);
          count+=frames.length-1;hits+=last.covered;
          assert.ok(last.stats.every(r=>r.n>=9&&r.n<=+cap));
          assert.ok(frames[g.length*9].stats.every(r=>r.n===9));
        });
        assert.equal(count,Number(selected));
        assert.equal(hits,Number(total[k]),[cap,noise,m].join(" "));
      }
    }
  });
  test(dataset+" changing future outcomes does not affect the next decision",()=>{
    const g=groups[0], n=9*g.length;
    const changed=structuredClone(g);
    for(const r of changed)for(const x of r.top.slice(9))x[2]+=30;
    const simulate=rows=>replay(rows,"posterior",36,"exact").slice(0,n+1).map(x=>x.best);
    assert.deepEqual(simulate(g),simulate(changed));
  });
}
