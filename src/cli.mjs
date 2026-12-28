import {readFileSync as read, mkdirSync, writeFileSync as write, statSync} from 'node:fs';
import {cpus} from 'node:os';
import {parseArgs} from 'node:util';
import {run} from './evaluate.mjs';

const {values:a}=parseArgs({options:Object.fromEntries(['prune','rounds','split','out','replay'].map(k=>[k,{type:'string'}]))});
if (a.replay && (a.prune || a.rounds || a.split)) throw Error('Replay uses the saved settings');
const saved=a.replay?JSON.parse(read(a.replay)):null;
const config=saved?.config || {split:a.split??'test',prune:Number(a.prune??60),rounds:Number(a.rounds??32)};
const {report}=await run(config,{
  data:read('data/optdigits.'+(config.split==='test'?'tes':'tra')),
  weights:read('model/weights.f32'), training:JSON.parse(read('model/training.json'))
},saved);
report.runtime+=' '+cpus()[0]?.model;
const dir=a.out??('runs/'+Date.now());
mkdirSync(dir,{recursive:true});
for (const model of report.models) {
  const path=dir+'/'+model.kind+'.wbt';
  write(path,Buffer.from(model.base64,'base64'),{flag:'wx'});
  if (statSync(path).size!==model.bytes || read(path).toString('base64')!==model.base64) throw Error('Disk mismatch');
}
write(dir+'/report.json',JSON.stringify(report,null,2)+'\n',{flag:'wx'});
console.log(report.runtime,config,report.n,dir);
console.table(report.models.map(({kind,bytes,metrics:m,latency:l})=>({kind,bytes,
  accuracy:m.accuracy.toFixed(5),ece:m.ece.toFixed(5),logLoss:m.logLoss.toFixed(4),lost:m.lost,
  fixed:m.fixed,changed:m.changed,rmse:m.logitRMSE.toFixed(4),p50:l.p50.toFixed(3),p95:l.p95.toFixed(3)})));
if (saved) console.log('Replay matched model bytes, metrics and provenance. Timing remeasured.');
