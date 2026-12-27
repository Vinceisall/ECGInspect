const {test}=require("node:test");
const assert=require("node:assert/strict");
const fs=require("node:fs"),path=require("node:path"),vm=require("node:vm");
const read=p=>fs.readFileSync(path.join(__dirname,"..",p),"utf8");
const load=p=>JSON.parse(read("multi/"+p+".json"));
const html=read("web/multi.html");
function run(cases){
 const data={results:load("summary").results,rows:load("ranks"),transitions:load("transitions").results.totals,cases};
 const el=()=>({value:0,children:[],append(x){this.children.push(x)},replaceChildren(){this.children=[]},
   setAttribute(){},focus(){},getContext(){return new Proxy({},{get:()=>()=>{}})}});
 const ui=Object.fromEntries([...html.matchAll(/ id="(\w+)"/g)].map(m=>[m[1],el()]));
 ui.scene.value="mixed";ui.method.value="noise";ui.budget.value="18";
 const document={getElementById:k=>ui[k],createElement:el};
 vm.runInNewContext(html.split("<script>")[1].split("</script>")[0].replace("/*DATA*/null",JSON.stringify(data)),{document});
 return ui;
}
test("Replay changes budget, scene and 180-window ranking independently",()=>{
 const ui=run();
 assert.equal(ui.record.children.length,80);
 assert.match(ui.total.textContent,/980 \/ 2472/);
 assert.equal(ui.cells.children.length,180);
 ui.record.value=79;ui.method.value="spectral";ui.method.onchange();
 ui.cells.children[179].onclick();
 assert.match(ui.detail.textContent,/180 段/);
 ui.scene.value="natural";ui.budget.value="9";ui.scene.onchange();
 assert.equal(ui.performance.children[3].children[1].textContent,543);
 assert.equal(ui.confusion.children.length,4);
});
test("Optional paired traces are labelled as mixed-signal outcomes",()=>{
 const ui=run([{kind:1,record:"demo",index:0,traces:[[0,1],[1,0]],actual:1,predicted:.5,noise:1,count:5}]);
 assert.equal(ui.examples.hidden,false);
 assert.match(ui.caseText.textContent,/实际 1 次/);
});
