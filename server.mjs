import {createServer} from 'node:http';
import {readFile} from 'node:fs/promises';
import {extname} from 'node:path';
const files=['index.html','style.css','app.mjs','worker.mjs','src/codec.mjs','src/evaluate.mjs',
  'src/data.mjs','model/training.json','model/weights.f32','data/optdigits.tra','data/optdigits.tes'];
const types={'.html':'text/html','.css':'text/css','.mjs':'text/javascript','.json':'application/json'};
const server=createServer(async(req,res)=>{
  const path=req.url==='/'?'index.html':req.url.slice(1);
  if (req.method!=='GET' || !req.url.startsWith('/') || !files.includes(path)) return res.writeHead(404).end();
  try {
    const data=await readFile(new URL(path,import.meta.url));
    res.writeHead(200,{'Content-Type':types[extname(path)]||'application/octet-stream',
      'Cross-Origin-Opener-Policy':'same-origin','Cross-Origin-Embedder-Policy':'require-corp','Cache-Control':'no-store','Content-Security-Policy':"default-src 'self'; style-src 'self' 'unsafe-inline'; img-src data:; frame-ancestors 'none'"});
    res.end(data);
  } catch {res.writeHead(500).end();}
});
server.listen(Number(process.env.PORT??4173),'127.0.0.1',()=>{
  console.log('http://127.0.0.1:'+server.address().port);
});
