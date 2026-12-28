const $=id=>document.getElementById(id);
const fmt=n=>n.toLocaleString('en-US');
const pct=n=>(n*100).toFixed(2)+'%';
const pp=n=>(n>0?'+':'')+(n*100).toFixed(2)+' pp';
const names={dense:'Dense FP32',sparse:'Sparse FP32',int8:'Quantized INT8',int4:'Packed INT4'};
const descriptions={dense:'Uncompressed reference',sparse:'Magnitude pruning · CSR',int8:'8-bit codes · per-row scales',int4:'Two weights per byte · per-row scales'};
const key='weightbench-v1';
let current, selected='int4', cursor=0;

function save(name,content,mime) {
  const url=URL.createObjectURL(new Blob([content],{type:mime}));
  const a=document.createElement('a');
  a.href=url;
  a.download=name;
  a.click();
  setTimeout(()=>URL.revokeObjectURL(url),2000);
}

function settings() {
  return {split:$('split').value,prune:+$('prune').value,rounds:+$('rounds').value};
}

function status() {
  $('amount').textContent=$('prune').value+'%';
  if (!current) return;
  const config=current.report.config;
  const dirty=JSON.stringify(config)!==JSON.stringify(settings());
  $('status').textContent=(dirty?'Settings changed · Showing ':'Completed · ')+
    config.split+' · '+config.prune+'% pruned · '+config.rounds+' rounds';
  $('status').className=dirty?'warning':'';
  $('parity').textContent='✓ Exact reload · '+fmt(current.report.n*40)+' logits';
}

function begin(e) {
  e?.preventDefault();
  const config=settings();
  const controls=document.querySelectorAll('#controls input,#controls select,#controls button,#export');
  controls.forEach(c=>c.disabled=true);
  $('results').hidden=true;
  $('status').textContent='Evaluating four models on this CPU…';
  $('parity').textContent='';
  const worker=new Worker('worker.mjs',{type:'module'});
  function finish(data) {
    worker.terminate();
    controls.forEach(c=>c.disabled=false);
    if (data.error) {
      current=null;
      $('export').disabled=true;
      $('status').textContent='Run failed. '+data.error;
      return;
    }
    current=data;
    try { localStorage.setItem(key,JSON.stringify(config)); } catch {}
    status();
    render();
    $('results').hidden=false;
  }
  worker.onerror=()=>finish({error:'Cannot start worker. Use node server.mjs on localhost.'});
  worker.onmessage=({data})=>finish(data);
  worker.postMessage(config);
}

function render() {
  const {models,n}=current.report;
  const maxBytes=Math.max(...models.map(m=>m.bytes));
  const base=models[0];
  const active=models.find(m=>m.kind===selected);
  const {metrics:m,bytes}=active;
  $('scores').innerHTML=models.map(({kind,bytes,metrics:t,latency:l})=>`
    <tr class="${kind}" data-kind="${kind}">
    <td><button aria-pressed="${selected===kind}"><i></i>${names[kind]}</button></td>
    <td><div class="bar"><div><b style="width:${100*bytes/maxBytes}%"></b></div>${fmt(bytes)} B</div></td>
    <td>${pct(t.accuracy)}</td><td>${pct(t.ece)}</td><td>${l.p50.toFixed(2)}</td>
    <td>${l.p95.toFixed(2)}</td><td>${t.logitRMSE.toFixed(4)}</td></tr>`).join('');
  $('scores').querySelectorAll('tr').forEach(tr=>tr.onclick=()=>{
    selected=tr.dataset.kind;
    render();
    $('scores').querySelector('[aria-pressed=true]').focus({preventScroll:true});
  });
  const reduction=1-bytes/base.bytes;
  $('inspect').innerHTML=`<div class="line ${selected}"><h2><i></i>${names[selected]}</h2>
    <button id="download">Save .wbt ↓</button></div><p>${descriptions[selected]}</p>
    <div class="pair"><div><strong>${pct(Math.abs(reduction))}</strong>${reduction<0?'larger':'saved'} vs dense</div>
    <div><strong>${pp(m.accuracy-base.metrics.accuracy)}</strong>accuracy change</div></div>
    <dl>${[['Correct',fmt(m.correct)+' / '+fmt(n)],['Zero weights',fmt(m.zeros)+' / 3,552'],
    ['Weight RMSE',m.weightRMSE.toFixed(5)],['Max |weight error|',m.weightMax.toFixed(5)],
    ['Max |logit error|',m.logitMax.toFixed(5)],['Changed labels',m.changed]]
      .map(([label,value])=>`<div><dt>${label}</dt><dd>${value}</dd></div>`).join('')}</dl>`;
  $('download').onclick=()=>save(selected+'.wbt',Uint8Array.from(atob(active.base64),c=>c.charCodeAt(0)),'application/octet-stream');
  $('filter').innerHTML=[['all','Errors',n-m.correct],['lost','New errors',m.lost],['fixed','Fixed',m.fixed],['changed','Changed',m.changed]]
    .map(([v,label,count])=>`<option value="${v}">${label} (${count})</option>`).join('');
  $('filter').value=m.lost?'lost':'all';
  showCases(0);
  $('bins').innerHTML=`<div class="mini">ECE ${pct(m.ece)} · Log loss ${m.logLoss.toFixed(4)} · Brier ${m.brier.toFixed(4)}</div>
    <table><thead><tr><th>Range</th><th>Count</th><th>Confidence</th><th>Accuracy</th></tr></thead><tbody>
    ${m.bins.map((b,i)=>`<tr><td>${10*i}–${10*i+10}%</td><td>${b.count}</td>
    <td>${b.count?pct(b.confidence):'—'}</td><td>${b.count?pct(b.accuracy):'—'}</td></tr>`).join('')}</tbody></table>`;
  const header=m.confusion.map((_,i)=>`<th>${i}</th>`).join('');
  $('matrix').innerHTML=`<table><thead><tr><th></th>${header}</tr></thead><tbody>${m.confusion.map((row,i)=>
    `<tr><th>${i}</th>${row.map((v,j)=>`<td title="True ${i}, predicted ${j}: ${v}" style="background:${i===j?'#d7f1e8':v?'rgba(255,121,65,'+Math.min(.8,.15+v/20)+')':'#f6f7f9'}">${v||'·'}</td>`).join('')}</tr>`).join('')}</tbody></table>`;
}

function showCases(index) {
  const filter=$('filter').value;
  const cases=current.details[selected].filter(({label,y,base})=>({
    all:label!==y,lost:base===y && label!==y,fixed:base!==y && label===y,changed:label!==base
  })[filter]);
  if (!cases.length) {
    $('cases').innerHTML='<p class="empty">No matching samples for this model.</p>';
    return;
  }
  cursor=(index+cases.length)%cases.length;
  const item=cases[cursor];
  const {x}=current.rows.find(r=>r.id===item.id);
  $('cases').innerHTML=`<p>Sorted by ${names[selected]} confidence, highest first</p>
    <div class="case"><div class="pixel" role="img" aria-label="Digit sample ${item.id}">
    ${Array.from(x,v=>`<b style="opacity:${v}"></b>`).join('')}</div>
    <div class="answers"><div>True digit <strong>${item.y}</strong></div>
    ${[['Dense FP32',item.base,item.baseConf],[names[selected],item.label,item.confidence]].slice(0,selected==='dense'?1:2)
    .map(([name,label,conf])=>`<div>${name} <span>${pct(conf)}</span><strong class="${label===item.y?'hit':'miss'}">${label}</strong></div>`).join('')}</div></div>
    <div class="line pager"><span>${current.report.config.split==='test'?'Test':'Training'} row #${item.id}</span>
    <button id="prev" aria-label="Previous example">←</button>${cursor+1} of ${cases.length}
    <button id="next" aria-label="Next example">→</button></div>`;
  for (const [id,delta] of [['prev',-1],['next',1]]) $(id).onclick=()=>{
    showCases(cursor+delta);
    $(id).focus({preventScroll:true});
  };
}

try {
  const saved=JSON.parse(localStorage.getItem(key));
  if (saved && ['test','validation'].includes(saved.split) && [12,32,80].includes(saved.rounds)
      && Number.isInteger(saved.prune)) {
    for (const id of ['split','prune','rounds']) $(id).value=saved[id];
  }
} catch {}
$('help').onclick=()=>$('method').showModal();
$('controls').oninput=status;
$('controls').onsubmit=begin;
$('filter').onchange=()=>showCases(0);
$('export').onclick=()=>save('report.json',JSON.stringify(current.report,null,2),'application/json');
status();
begin();
