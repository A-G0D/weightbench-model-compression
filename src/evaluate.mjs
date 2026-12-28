import {kinds, checkpoint, compress, encode, decode, predictor, errors} from './codec.mjs';
import {loadData, splitTraining, sha256, hashes} from './data.mjs';

function predict(z) {
  const top=Math.max(...z), label=z.indexOf(top);
  const p=z.map(v => Math.exp(v-top));
  const sum=p.reduce((a,b)=>a+b,0);
  return {label, confidence:1/sum, probabilities:p.map(v=>v/sum)};
}

export function evaluate(rows, model, original, reference) {
  const infer=predictor(model), before=predictor(original), dense=predictor(reference);
  const confusion=Array.from({length:10},()=>Array(10).fill(0));
  const bins=Array.from({length:10},()=>({count:0,accuracy:0,confidence:0}));
  let correct=0, changed=0, lost=0, fixed=0, logLoss=0, brier=0, sq=0, max=0;
  const cases=[];
  for (const {x,y,id} of rows) {
    const z=infer(x), expected=before(x), baseline=dense(x);
    for (let j=0;j<10;j++) {
      if (!Object.is(z[j],expected[j]) || !Number.isFinite(z[j])) throw Error('Reload mismatch');
      const diff=z[j]-baseline[j];
      sq+=diff*diff;
      max=Math.max(max,Math.abs(diff));
    }
    const {label,confidence,probabilities:p}=predict(z);
    const ref=predict(baseline);
    const hit=Number(label===y);
    correct+=hit;
    changed+=Number(label!==ref.label);
    fixed+=Number(hit && ref.label!==y);
    lost+=Number(!hit && ref.label===y);
    confusion[y][label]++;
    const bin=bins[Math.min(9,Math.floor(confidence*10))];
    bin.count++;
    bin.accuracy+=hit;
    bin.confidence+=confidence;
    logLoss-=Math.log(p[y]);
    for (let c=0;c<10;c++) brier+=(p[c]-Number(c===y))**2;
    if (!hit || label!==ref.label) cases.push({id,y,label,confidence,base:ref.label,baseConf:ref.confidence});
  }
  const n=rows.length;
  let ece=0;
  for (const bin of bins) {
    if (!bin.count) continue;
    bin.accuracy/=bin.count;
    bin.confidence/=bin.count;
    ece+=Math.abs(bin.accuracy-bin.confidence)*bin.count/n;
  }
  return {metrics:{correct,accuracy:correct/n,changed,lost,fixed,ece,logLoss:logLoss/n,
    brier:brier/n,logitRMSE:Math.sqrt(sq/(10*n)),logitMax:max,confusion,bins,
    ...errors(reference,model),exactLogits:n*10}, cases:cases.sort((a,b)=>b.confidence-a.confidence)};
}

const block=512, warmup=4;
function benchmark(models,rows,rounds) {
  const engines=models.map(predictor), samples=models.map(()=>[]);
  let sink=0;
  for (let r=-warmup;r<rounds;r++) {
    for (let k=0;k<models.length;k++) {
      const i=(k+r+warmup)%models.length, infer=engines[i];
      const start=performance.now();
      for (let j=0;j<block;j++) {
        const z=infer(rows[((r+warmup)*block+j)%rows.length].x);
        sink+=z[j%10];
      }
      const elapsed=performance.now()-start;
      if (r>=0) samples[i].push(elapsed*1000/block);
    }
  }
  if (!Number.isFinite(sink)) throw Error('Invalid benchmark');
  return samples.map(us=>{
    const sorted=us.slice().sort((a,b)=>a-b);
    return {us,p50:sorted[Math.ceil(rounds*.50)-1],p95:sorted[Math.ceil(rounds*.95)-1]};
  });
}

export async function run(config, files, replay=null) {
  const {split,prune,rounds}=config;
  if (!['validation','test'].includes(split) || ![12,32,80].includes(rounds) ||
      !Number.isInteger(prune) || prune<0 || prune>100) throw Error('Invalid run settings');
  const key=split==='test'?'tes':'tra';
  const data=await loadData(files.data,key);
  const rows=key==='tra'?splitTraining(data).validation:data;
  const digest=await sha256(files.weights);
  if (digest!==files.training.checkpointSHA256 || hashes.tra!==files.training.trainSHA256)
    throw Error('Checkpoint metadata mismatch');
  const base=checkpoint(files.weights);
  const report={format:'weightbench/1', config:{split,prune,rounds}, n:rows.length,
    source:'E. Alpaydin & C. Kaynak, Optdigits (1998), https://doi.org/10.24432/C50P49, CC BY 4.0 https://creativecommons.org/licenses/by/4.0/ • normalized inputs, learned weights and computed metrics',
    dataSHA256:hashes[key], checkpointSHA256:digest, training:files.training,
    timing:{warmup,block,unit:'microseconds per input, block means',scope:'normalized input through logits'},
    models:[]};
  const models=[], details={};
  for (const [i,kind] of kinds.entries()) {
    const original=compress(base,kind,prune);
    const expected=encode(original);
    const bytes=replay ? Uint8Array.from(atob(replay.models[i].base64),c=>c.charCodeAt(0)) : expected;
    if (bytes.length!==expected.length || !expected.every((b,j)=>bytes[j]===b)) throw Error(kind+' artifact differs');
    const model=decode(bytes);
    if (encode(model).some((b,j)=>bytes[j]!==b) || encode(model).length!==bytes.length)
      throw Error(kind+' failed re-encoding');
    const {metrics,cases}=evaluate(rows,model,original,base);
    details[kind]=cases;
    models.push(model);
    report.models.push({kind,bytes:bytes.length,sha256:await sha256(bytes),
      base64:btoa(String.fromCharCode(...bytes)),metrics});
  }
  if (replay) {
    const saved=structuredClone(replay);
    delete saved.runtime;
    delete saved.created;
    for (const entry of saved.models) delete entry.latency;
    // Math.exp/log can differ in the last bits across JS engines.
    if (!equivalent(report,saved)) throw Error('Report metrics or provenance differ');
  }
  const latency=benchmark(models,rows,rounds);
  report.models.forEach((e,i)=>e.latency=latency[i]);
  report.runtime=typeof process==='object' ? 'Node '+process.version+' '+process.platform+' '+process.arch : navigator.userAgent;
  report.created=new Date().toISOString();
  return {report,details,rows};
}

function equivalent(a,b) {
  if (a===b) return true;
  if (typeof a==='number' && typeof b==='number') return Math.abs(a-b)<1e-11;
  if (!a || !b || typeof a!=='object' || typeof b!=='object' || Array.isArray(a)!==Array.isArray(b)) return false;
  return Object.keys(a).length===Object.keys(b).length && Object.keys(a).every(k=>equivalent(a[k],b[k]));
}
