import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {kinds, checkpoint, compress, encode, decode, predictor, errors} from '../src/codec.mjs';
import {loadData} from '../src/data.mjs';

const base=checkpoint(readFileSync('model/weights.f32'));
const rows=await loadData(readFileSync('data/optdigits.tes'),'tes');
for (const kind of kinds) {
  const model=compress(base,kind);
  const bytes=encode(model);
  const restored=decode(bytes);
  assert.deepEqual(model,restored);
  assert.deepEqual(encode(restored),bytes);
  const a=predictor(model), b=predictor(restored);
  for (const {x} of rows) assert.deepEqual(a(x),b(x));
  console.log(kind,bytes.length,errors(base,restored));
  assert.throws(() => decode(bytes.subarray(1)));
  assert.throws(() => decode(bytes.subarray(0,-1)));
  assert.throws(() => decode(Uint8Array.from([...bytes,0])));
  const corrupt=bytes.slice();
  corrupt[4]=5;
  assert.throws(() => decode(corrupt));
}
assert.equal(errors(base,compress(base,'sparse',0)).weightMax,0);
assert.equal(errors(base,compress(base,'sparse',100)).zeros,3552);
const test=structuredClone(base);
test.layers[0].w.fill(0);
test.layers[0].w.set([-7,7,0,-1]);
const q=compress(test,'int4').layers[0];
assert.deepEqual(Array.from(q.codes.slice(0,2)),[0x79,0xf0]);
assert.equal(q.scales[1],1);
