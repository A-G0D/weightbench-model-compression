import assert from 'node:assert/strict';
import {readFileSync as read} from 'node:fs';
import {loadData,splitTraining} from '../src/data.mjs';
import {run} from '../src/evaluate.mjs';

const tra=read('data/optdigits.tra');
const {fit,validation}=splitTraining(await loadData(tra,'tra'));
assert.equal(fit.length,3184);
assert.equal(validation.length,639);
assert.equal(new Set([...fit,...validation].map(r=>r.id)).size,3823);
const files={
  weights:read('model/weights.f32'), data:read('data/optdigits.tes'),
  training:JSON.parse(read('model/training.json'))
};
const report=JSON.parse(read('evidence/test.json'));
const {config}=report;
const {details}=await run(config,files,report);
assert.equal(details.int4.find(c=>c.y===c.base).id,564);
assert.equal(details.int4.find(c=>c.y===c.label).id,923);
assert.equal(details.dense[0].id,78);
assert.equal(details.sparse.find(c=>c.y===c.base).id,431);
assert.equal(details.int8.filter(c=>c.label!==c.base).length,0);
await assert.rejects(run({...config,prune:101},files),/Invalid run/);
await assert.rejects(run(config,{...files,data:tra}),/Unexpected Optdigits/);
const damaged=structuredClone(report);
damaged.models[3].base64=damaged.models[3].base64.slice(4);
await assert.rejects(run(config,files,damaged),/artifact differs/);
const modified=structuredClone(report);
modified.models[1].metrics.accuracy=1;
await assert.rejects(run(config,files,modified),/metrics or provenance/);
const noPrune=await run({split:'validation',rounds:12,prune:0},{...files,data:tra});
assert.equal(noPrune.report.models[1].metrics.changed,0);
assert.equal(noPrune.report.models[1].metrics.logitMax,0);
assert.ok(noPrune.report.models[1].bytes>noPrune.report.models[0].bytes);
console.log('Split integrity, held-out failures, replay rejection and zero pruning PASS');
