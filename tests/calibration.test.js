const {test}=require('node:test');
const assert=require('node:assert/strict');
const fs=require('node:fs'), path=require('node:path'), vm=require('node:vm');
const root=path.join(__dirname,'..');
test('Offline calibration demo covers every method, record and populated band',()=>{
 const data={};
 for(const s of ['first','next','internal']){
   const read=n=>fs.readFileSync(path.join(root,'calibration',s+n),'utf8');
   data[s]={summary:JSON.parse(read('.json'))};
   for(const suffix of ['records','bins']){
     const [head,...rows]=read('-'+suffix+'.csv').trim().split(/\r?\n/).map(x=>x.split(','));
     data[s][suffix]=rows.map(row=>Object.fromEntries(head.map((key,i)=>[key,row[i]])));
   }
 }
 const load=name=>fs.readFileSync(path.join(root,'calibration',name),'utf8');
 data.audit={summary:JSON.parse(load('sensitivity/summary.json'))['10']['0']};
 data.later={summary:JSON.parse(load('later/results.json')).supported};
 for(const s of ['audit','later'])for(const suffix of ['records','bins']){
   const [head,...rows]=load((s==='audit'?'sensitivity/':'later/supported-')+suffix+'.csv').trim().split(/\r?\n/).map(x=>x.split(','));
   data[s][suffix]=rows.map(row=>Object.fromEntries(head.map((key,i)=>[key,row[i]]))).filter(r=>s!=='audit'||r.block==='0');
 }
 const html=fs.readFileSync(path.join(root,'web/calibration.html'),'utf8');
 const script=html.split('<script>')[1].split('</script>')[0].replace('/*DATA*/null',JSON.stringify(data));
 const ui={set:{value:'first'},order:{value:'asc'}};
 vm.runInNewContext(script,{document:{getElementById:id=>ui[id]??={}}});
 for(const s in data){
   ui.set.value=s;ui.set.onchange();
   for(const method of Object.keys(data[s].summary).filter(m=>!['raw','pooled'].includes(m))){
     assert.ok(ui.method.innerHTML.includes('value="'+method+'"'));
     ui.method.value=method;ui.method.onchange();
     const count=s==='internal'?90:84;
     assert.equal(ui.rows.innerHTML.split('<tr>').length-1,count);
     assert.equal(ui.bands.innerHTML.split('<tr>').length-1,data[s].bins.filter(r=>r.method===method).length);
     assert.doesNotMatch(ui.stats.innerHTML+ui.bands.innerHTML+ui.rows.innerHTML,/NaN|undefined/);
     const before=ui.rows.innerHTML;
     ui.order.value='desc';ui.order.onchange();assert.notEqual(ui.rows.innerHTML,before);
     ui.order.value='asc';ui.order.onchange();
   }
 }
});

