export const kinds = ['dense','sparse','int8','int4'];
const widths = [64,48], heights = [48,10];
const weightCount = 3552;

function check(ok) {
  if (!ok) throw Error('Invalid WBT model');
}

export function checkpoint(bytes) {
  check(bytes.length === (weightCount+58)*4);
  const view = new DataView(bytes.buffer,bytes.byteOffset,bytes.length);
  const all = Float32Array.from({length:bytes.length/4}, (_,i) => view.getFloat32(4*i,true));
  check(all.every(Number.isFinite));
  return {kind:'dense', layers:widths.map((cols,i) => ({
    cols, rows:heights[i],
    w:i ? all.slice(3072,weightCount) : all.slice(0,3072),
    bias:i ? all.slice(weightCount+48) : all.slice(weightCount,weightCount+48)
  }))};
}

export function compress(base,kind,prune=60) {
  check(base.kind==='dense' && kinds.includes(kind));
  if (kind==='dense') return base;
  return {kind,layers:base.layers.map(({rows,cols,bias,w}) => {
    if (kind==='sparse') {
      check(Number.isInteger(prune) && prune>=0 && prune<=100);
      // Stable ties in row-major order. Store only nonzeros, sorted by column.
      const sorted = Array.from(w.keys()).sort((a,b) => Math.abs(w[a])-Math.abs(w[b]));
      const drop = new Set(sorted.slice(0, Math.round(w.length*prune/100)));
      const ptr=[0], idx=[], values=[];
      for (let i=0;i<w.length;i++) {
        if (!drop.has(i) && w[i]!==0) {
          idx.push(i%cols);
          values.push(w[i]);
        }
        if ((i+1)%cols===0) ptr.push(values.length);
      }
      return {rows,cols,bias,ptr:Uint16Array.from(ptr),idx:Uint8Array.from(idx),w:Float32Array.from(values)};
    }
    const packed = kind==='int4';
    const limit = packed ? 7 : 127;
    const codes = packed ? new Uint8Array(w.length/2) : new Int8Array(w.length);
    const scales = new Float32Array(rows);
    for (let r=0; r<rows; r++) {
      let peak=0;
      for (let j=0; j<cols; j++) peak=Math.max(peak,Math.abs(w[r*cols+j]));
      scales[r] = peak/limit || 1;
      for (let j=0; j<cols; j++) {
        const i = r*cols+j;
        const q = Math.max(-limit,Math.min(limit, Math.round(w[i]/scales[r])));
        if (packed) codes[i>>1] |= (q & 15) << (4*(i&1));
        else codes[i] = q;
      }
    }
    return {rows,cols,bias,scales,codes};
  })};
}

export function encode({kind,layers}) {
  const bytes = new Uint8Array(20000);
  const view = new DataView(bytes.buffer);
  bytes.set([87,66,84,49,kinds.indexOf(kind),64,48,10]);
  let pos=8;
  function floats(array) {
    for (const value of array) {
      view.setFloat32(pos,value,true);
      pos+=4;
    }
  }
  for (const layer of layers) {
    floats(layer.bias);
    if (kind==='sparse') {
      for (const offset of layer.ptr) {
        view.setUint16(pos,offset,true);
        pos+=2;
      }
      bytes.set(layer.idx,pos);
      pos+=layer.idx.length;
    }
    if (layer.w) floats(layer.w);
    else {
      floats(layer.scales);
      bytes.set(layer.codes,pos);
      pos+=layer.codes.length;
    }
  }
  return bytes.slice(0,pos);
}

function signed4(value) {
  return (value<<28)>>28;
}

export function decode(bytes) {
  const view = new DataView(bytes.buffer,bytes.byteOffset,bytes.byteLength);
  const kind=kinds[bytes[4]];
  check(kind && view.getUint32(0)===0x57425431 && bytes[5]===64 && bytes[6]===48 && bytes[7]===10);
  let pos=8;
  function floats(n) {
    const values = Float32Array.from({length:n}, () => {
      pos+=4;
      return view.getFloat32(pos-4,true);
    });
    check(values.every(Number.isFinite));
    return values;
  }
  const layers=widths.map((cols,i) => {
    const rows=heights[i], bias=floats(rows);
    if (kind==='dense') return {cols,rows,bias,w:floats(rows*cols)};
    if (kind==='sparse') {
      const ptr=Uint16Array.from({length:rows+1}, () => {
        pos+=2;
        return view.getUint16(pos-2,true);
      });
      const n=ptr[rows];
      check(ptr[0]===0 && n<=rows*cols);
      const idx=Uint8Array.from(bytes.subarray(pos,pos+n));
      pos+=n;
      for (let r=0;r<rows;r++) {
        check(ptr[r]<=ptr[r+1] && ptr[r+1]<=n);
        for (let j=ptr[r];j<ptr[r+1];j++) check(idx[j]<cols && (j===ptr[r] || idx[j]>idx[j-1]));
      }
      return {cols,rows,bias,ptr,idx,w:floats(n)};
    }
    const scales=floats(rows);
    check(scales.every(x => x>0));
    const n = kind==='int4' ? rows*cols/2 : rows*cols;
    const codes=(kind==='int4'?Uint8Array:Int8Array).from(bytes.subarray(pos,pos+n));
    check(codes.every(c => kind==='int4' ? (c&15)!==8 && (c>>4)!==8 : c!==-128));
    pos+=n;
    return {cols,rows,bias,scales,codes};
  });
  check(pos===bytes.length);
  return {kind,layers};
}

// Compile once per layer, keep compressed data in the hot loop.
function dot({cols,w,ptr,idx,scales,codes},kind) {
  if (kind==='sparse') return (x,r) => {
    let sum=0;
    for (let k=ptr[r];k<ptr[r+1];k++) sum+=w[k]*x[idx[k]];
    return sum;
  };
  if (kind==='int4') return (x,r) => {
    let sum=0;
    for (let j=0,k=r*cols/2;j<cols;j+=2,k++) {
      const pair=codes[k];
      sum+=signed4(pair)*x[j];
      sum+=signed4(pair>>4)*x[j+1];
    }
    return sum*scales[r];
  };
  if (kind==='int8') return (x,r) => {
    let sum=0;
    for (let j=0,k=r*cols;j<cols;j++,k++) sum+=codes[k]*x[j];
    return sum*scales[r];
  };
  return (x,r) => {
    let sum=0;
    for (let j=0,k=r*cols;j<cols;j++,k++) sum+=w[k]*x[j];
    return sum;
  };
}

export function predictor({kind,layers:[a,b]}) {
  const hidden=new Float64Array(48), logits=new Float64Array(10);
  const first=dot(a,kind), second=dot(b,kind);
  // Scratch logits expire on the next call.
  return x => {
    for (let h=0;h<48;h++) hidden[h]=Math.max(0,first(x,h)+a.bias[h]);
    for (let c=0;c<10;c++) logits[c]=second(hidden,c)+b.bias[c];
    return logits;
  };
}

export function errors(base,model) {
  let zeros=0, sq=0, max=0;
  model.layers.forEach((layer,i) => {
    const f=dot(layer, model.kind);
    const unit=new Float64Array(layer.cols);
    for (let j=0;j<layer.cols;j++) {
      unit[j]=1;
      for (let r=0;r<layer.rows;r++) {
        const value=f(unit,r);
        const diff=value-base.layers[i].w[r*layer.cols+j];
        zeros+=Number(!value);
        sq+=diff*diff;
        max=Math.max(max,Math.abs(diff));
      }
      unit[j]=0;
    }
  });
  return {zeros,weightRMSE:Math.sqrt(sq/weightCount),weightMax:max};
}
