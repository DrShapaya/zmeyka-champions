function hue(r, g, b, max, range) {
  if (!range) return 0;
  const sector = max === r ? (g - b) / range : max === g ? 2 + (b - r) / range : 4 + (r - g) / range;
  return ((sector * 60) + 360) % 360;
}

export function detectBoxCandidates({ data, width, height }, [red, green, blue]) {
  const sampleMax = Math.max(red, green, blue);
  const sampleRange = sampleMax - Math.min(red, green, blue);
  if (sampleRange < 20) return [];
  const sampleHue = hue(red, green, blue, sampleMax, sampleRange);
  const mask = new Uint8Array(width * height);
  const queue = new Int32Array(mask.length);

  for (let pixel = 0; pixel < mask.length; pixel++) {
    const offset = pixel * 4;
    const r = data[offset], g = data[offset + 1], b = data[offset + 2];
    const max = Math.max(r, g, b);
    const range = max - Math.min(r, g, b);
    if (max < 48 || range < 24 || range / max < .26 || data[offset + 3] < 128) continue;
    const delta = Math.abs(hue(r, g, b, max, range) - sampleHue);
    if (Math.min(delta, 360 - delta) <= 23) mask[pixel] = 1;
  }

  const regions = [];
  const minArea = Math.max(32, Math.ceil(mask.length * .00035));
  for (let start = 0; start < mask.length; start++) {
    if (!mask[start]) continue;
    let tail = 0;
    let left = width, right = 0, top = height, bottom = 0;
    add(start);
    for (let head = 0; head < tail; head++) {
      const pixel = queue[head];
      const x = pixel % width;
      const y = Math.floor(pixel / width);
      left = Math.min(left, x);
      right = Math.max(right, x);
      top = Math.min(top, y);
      bottom = Math.max(bottom, y);
      if (x > 0) add(pixel - 1);
      if (x < width - 1) add(pixel + 1);
      if (y > 0) add(pixel - width);
      if (y < height - 1) add(pixel + width);
    }

    const boxWidth = right - left + 1;
    const boxHeight = bottom - top + 1;
    const ratio = Math.min(boxWidth, boxHeight) / Math.max(boxWidth, boxHeight);
    const fill = tail / (boxWidth * boxHeight);
    if (tail >= minArea && tail < mask.length * .35 && ratio >= 1 / 3 && fill >= .42) {
      regions.push({ x: left, y: top, width: boxWidth, height: boxHeight, area: tail });
    }

    function add(pixel) {
      if (!mask[pixel]) return;
      mask[pixel] = 0;
      queue[tail++] = pixel;
    }
  }
  return regions.sort((a, b) => b.area - a.area);
}
