import {run} from './src/evaluate.mjs';
async function fetchFile(path,json=false) {
  const response=await fetch(path);
  if (!response.ok) throw Error('Cannot load '+path);
  return json?response.json():new Uint8Array(await response.arrayBuffer());
}

self.onmessage=async ({data:config})=>{
  try {
    const [weights,training,data]=await Promise.all([
      fetchFile('model/weights.f32'),fetchFile('model/training.json',true),
      fetchFile('data/optdigits.'+(config.split==='test'?'tes':'tra'))
    ]);
    self.postMessage(await run(config,{weights,training,data}));
  } catch(e) {
    self.postMessage({error:e.message});
  }
};
