const {test}=require('node:test');
const assert=require('node:assert/strict');
const fs=require('node:fs'),vm=require('node:vm'),path=require('node:path');
test('Transfer demo aggregates records and reverses exclusions',()=>{
 const dir=path.join(__dirname,'..'),data={};
 for(const [key,folder] of [['st','transfer'],['long','transfer/replication']]){
   data[key]={};
   const raw=fs.readFileSync(path.join(dir,folder,'records.csv'),'utf8');
   const [columns,...rows]=raw.trim().split(/\r?\n/).map(r=>r.split(','));
   for(const row of rows){
     const item=Object.fromEntries(columns.map((c,i)=>[c,row[i]]));
     const group=data[key][item.record]??={};
     const stats=group[item.method]??={};
     for(const col of ['valid','actual','covered','total','swapped','loss_sum'])
       stats[col]=(stats[col]||0)+Number(item[col]);
   }
 }
 const ui={dataset:{value:'st'},order:{value:'gain'},ref:{value:'guarded'}};
 const source=fs.readFileSync(path.join(dir,'web/transfer.html'),'utf8').split('<script>')[1].split('</script>')[0];
 vm.runInNewContext(source.replace('/*DATA*/null',JSON.stringify(data)),{document:{getElementById:id=>ui[id]??={}}});
 assert.match(ui.stats.innerHTML,/953 → 973/);
 const original=ui.stats.innerHTML;
 ui.exclude.value='s30691';ui.exclude.onchange();
 assert.match(ui.flag.textContent,/85 条/);assert.doesNotMatch(ui.body.innerHTML,/s30691/);
 ui.exclude.value='';ui.exclude.onchange();assert.equal(ui.stats.innerHTML,original);
 ui.dataset.value='long';ui.dataset.onchange();
 assert.match(ui.flag.textContent,/7 条/);
 for(const ref of ['guarded','raw','fixed']){
   ui.ref.value=ref;ui.ref.onchange();
   for(const order of ['loss','gain','better','miss']){
     ui.order.value=order;ui.order.onchange();
     assert.equal(ui.body.innerHTML.split('<tr>').length-1,7);
     assert.doesNotMatch(ui.body.innerHTML+ui.stats.innerHTML,/undefined|NaN/);
   }
 }
});
