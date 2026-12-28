// Only the training file is read. Double-precision optimizer, FP32 checkpoint.
import {readFileSync, mkdirSync, writeFileSync} from 'node:fs';
import {loadData, splitTraining, random, shuffle, sha256, hashes} from './data.mjs';

const {fit, validation} = splitTraining(await loadData(readFileSync('data/optdigits.tra'), 'tra'));
const rng = random(7451);
const H = 48, out = H*64, biases = out + 10*H;
const w = new Float64Array(biases + H + 10);
const grad = w.slice(), m = w.slice(), v = w.slice();
for (let i=0; i<biases; i++) {
  w[i] = (rng()*2-1) * Math.sqrt(6 / (i<out ? 64 : H));
}
const hidden = new Float64Array(H), p = new Float64Array(10);
function example({x,y}, learn) {
  for (let h=0; h<H; h++) {
    let z = w[biases+h];
    for (let j=0; j<64; j++) z += x[j]*w[h*64+j];
    hidden[h] = Math.max(0,z);
  }
  for (let c=0; c<10; c++) {
    let z = w[biases+H+c];
    for (let h=0; h<H; h++) z += hidden[h]*w[out+c*H+h];
    p[c] = z;
  }
  const max = Math.max(...p);
  let sum=0;
  for (let c=0; c<10; c++) sum += (p[c]=Math.exp(p[c]-max));
  if (!learn) return -Math.log(p[y]/sum);
  for (let c=0; c<10; c++) {
    p[c] = p[c]/sum - Number(c===y);
    grad[biases+H+c] += p[c];
  }
  for (let h=0; h<H; h++) {
    if (hidden[h]===0) continue;
    let delta=0;
    for (let c=0; c<10; c++) {
      const i=out+c*H+h;
      grad[i] += p[c]*hidden[h];
      delta += p[c]*w[i];
    }
    grad[biases+h] += delta;
    for (let j=0; j<64; j++) grad[h*64+j] += delta*x[j];
  }
}

let step=0, best=Infinity, checkpoint, bestEpoch;
const curve = [];
for (let epoch=1; epoch<=50; epoch++) {
  shuffle(fit, rng);
  for (let start=0; start<fit.length; start+=64) {
    const batch = fit.slice(start,start+64);
    grad.fill(0);
    for (const row of batch) example(row,true);
    step++;
    const lr = epoch<=35 ? .004 : .001;
    const a = lr/(1-.9**step), b = 1/(1-.999**step);
    for (let i=0;i<w.length;i++) {
      const g = grad[i]/batch.length;
      m[i] = .9*m[i] + .1*g;
      v[i] = .999*v[i] + .001*g*g;
      w[i] -= a*m[i]/(Math.sqrt(v[i]*b)+1e-8);
    }
  }
  const loss = validation.reduce((s,row) => s+example(row,false),0)/validation.length;
  curve.push(loss);
  if (loss<best) {
    best=loss;
    bestEpoch=epoch;
    checkpoint=Float32Array.from(w);
  }
}
const dest = process.argv[2] || 'model';
mkdirSync(dest,{recursive:true});
const bytes = new Uint8Array(checkpoint.length*4);
const view = new DataView(bytes.buffer);
checkpoint.forEach((value,i) => view.setFloat32(i*4,value,true));
const meta = {architecture:[64,H,10], trainSHA256:hashes.tra, splitSeed:1447, trainSeed:7451,
  fit:fit.length, validation:validation.length, bestEpoch, checkpointSHA256:await sha256(bytes)};
console.log(meta);
writeFileSync(dest+'/weights.f32', bytes);
writeFileSync(dest+'/training.json', JSON.stringify({...meta, validationLogLoss:curve},null,2)+'\n');
