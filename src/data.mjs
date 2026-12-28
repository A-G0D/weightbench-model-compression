export const hashes = {
  tra: 'e1b683cc211604fe8fd8c4417e6a69f31380e0c61d4af22e93cc21e9257ffedd',
  tes: '6ebb3d2fee246a4e99363262ddf8a00a3c41bee6014c373ed9d9216ba7f651b8'
};

export async function sha256(bytes) {
  const hash = await crypto.subtle.digest('SHA-256', bytes);
  return Array.from(new Uint8Array(hash), b => b.toString(16).padStart(2, '0')).join('');
}

export async function loadData(bytes, split) {
  if (await sha256(bytes) !== hashes[split]) throw Error('Unexpected Optdigits data');
  return new TextDecoder().decode(bytes).trim().split('\n').map((line, i) => {
    const values = line.split(',').map(Number);
    return {id:i+1, y:values.pop(), x:Float64Array.from(values, v => v/16)};
  });
}

export function random(seed) {
  return () => {
    seed ^= seed << 13;
    seed ^= seed >>> 17;
    seed ^= seed << 5;
    return (seed >>> 0) / 4294967296;
  };
}

export function shuffle(items, rng) {
  for (let i=items.length-1; i>0; i--) {
    const j = Math.floor(rng() * (i+1));
    [items[i], items[j]] = [items[j], items[i]];
  }
  return items;
}

export function splitTraining(data) {
  const fit = [], validation = [], rng = random(1447);
  for (let c=0; c<10; c++) {
    const group = shuffle(data.filter(row => row.y===c), rng);
    validation.push(...group.splice(0, Math.round(group.length/6)));
    fit.push(...group);
  }
  return {fit, validation};
}
