// From a map ("how likely is a fault here?") to marked places. The same steps as
// fabric/regions.py; tests/test_phone_page.py checks that both give the same answer.

/** Largest (or smallest) value in a window around every place, along rows and then columns. */
function spread(marked, width, height, reach, wanted) {
  const pass = (from, step, length, other, otherStep) => {
    const to = new Uint8Array(from.length);
    for (let line = 0; line < other; line++) {
      for (let i = 0; i < length; i++) {
        let value = 1 - wanted;
        const last = Math.min(length - 1, i + reach);
        for (let j = Math.max(0, i - reach); j <= last; j++) {
          if (from[line * otherStep + j * step] === wanted) { value = wanted; break; }
        }
        to[line * otherStep + i * step] = value;
      }
    }
    return to;
  };
  return pass(pass(marked, 1, width, height, width), width, height, width, 1);
}

export function findRegions(fault, names, width, height, limits) {
  let marked = Uint8Array.from(fault, (value) => (value >= limits.mark_from ? 1 : 0));
  const reach = (Math.max(3, roundHalfEven(0.012 * Math.max(height, width))) | 1) >> 1;
  marked = spread(spread(marked, width, height, reach, 1), width, height, reach, 0);

  const label = new Int32Array(marked.length);
  const regions = [];
  for (let start = 0; start < marked.length; start++) {
    if (!marked[start] || label[start]) continue;
    const id = regions.length + 1;
    const places = [start];
    label[start] = id;
    for (let k = 0; k < places.length; k++) {
      const x = places[k] % width, y = (places[k] - x) / width;
      for (let dy = -1; dy <= 1; dy++) {
        for (let dx = -1; dx <= 1; dx++) {
          const nx = x + dx, ny = y + dy, next = ny * width + nx;
          if (nx < 0 || ny < 0 || nx >= width || ny >= height || !marked[next] || label[next]) continue;
          label[next] = id;
          places.push(next);
        }
      }
    }
    regions.push(places);
  }

  const kinds = limits.names.length;
  return regions
    .filter((places) => places.length >= limits.min_area * width * height)
    .sort((a, b) => b.length - a.length)
    .map((places) => {
      let weight = 0;
      const shares = new Float64Array(kinds);
      for (const p of places) {
        weight += fault[p];
        for (let k = 0; k < kinds; k++) shares[k] += names[p * kinds + k] * fault[p];
      }
      const best = shares.indexOf(Math.max(...shares));
      return {
        places,
        certainty: weight / places.length,
        name: limits.names[best],
        nameCertainty: shares[best] / Math.max(weight, 1e-9),
      };
    });
}

/** Python rounds 2.5 to 2 and JavaScript to 3. The two must agree. */
function roundHalfEven(value) {
  const floor = Math.floor(value);
  if (value - floor !== 0.5) return Math.round(value);
  return floor % 2 ? floor + 1 : floor;
}

/** The edges of a place as closed loops of [x, y] corners, for drawing. */
export function edges(places, width, height) {
  const inside = new Set(places);
  const next = new Map(); // from a corner to the corners that follow it
  const add = (ax, ay, bx, by) => {
    const key = ay * (width + 1) + ax;
    if (!next.has(key)) next.set(key, []);
    next.get(key).push([bx, by]);
  };
  for (const p of places) {
    const x = p % width, y = (p - x) / width;
    if (y === 0 || !inside.has(p - width)) add(x, y, x + 1, y);
    if (x === width - 1 || !inside.has(p + 1)) add(x + 1, y, x + 1, y + 1);
    if (y === height - 1 || !inside.has(p + width)) add(x + 1, y + 1, x, y + 1);
    if (x === 0 || !inside.has(p - 1)) add(x, y + 1, x, y);
  }
  const loops = [];
  for (const start of next.keys()) {
    let key = start;
    const loop = [];
    while (next.get(key)?.length) {
      const corner = next.get(key).pop();
      loop.push(corner);
      key = corner[1] * (width + 1) + corner[0];
    }
    if (loop.length) loops.push(loop);
  }
  return loops;
}
