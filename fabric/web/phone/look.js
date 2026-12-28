// Looks at one photo on the phone itself, with the small TensorFlow model (model/phone.tflite).
import { loadAndCompile, loadLiteRt, Tensor } from "./litert/index.js";
import { findRegions } from "./regions.js";

let model;
export let limits; // sizes, names and limits that belong to the model (model/phone.json)

export async function getReady() {
  limits = await (await fetch("model/phone.json")).json();
  await loadLiteRt(new URL("litert/wasm/", import.meta.url).href);
  model = await loadAndCompile(new URL("model/phone.tflite", import.meta.url).href, {
    accelerator: "wasm", // the processor: every phone has one, and the model is small
  });
}

/** Draws the photo at this size and returns its pixels. */
export function pixels(image, width, height) {
  const canvas = new OffscreenCanvas(width, height);
  const context = canvas.getContext("2d", { willReadFrequently: true });
  context.imageSmoothingQuality = "high";
  context.drawImage(image, 0, 0, width, height);
  return context.getImageData(0, 0, width, height).data;
}

/** What is wrong with the photo, or null. The same rules as fabric/quality.py. */
export function problemWith(image) {
  if (Math.min(image.width, image.height) < 200) {
    return "The photo is too small. Use one with at least 200 pixels on each side.";
  }
  const scale = Math.min(1, 640 / Math.max(image.width, image.height));
  const width = Math.round(image.width * scale), height = Math.round(image.height * scale);
  const data = pixels(image, width, height);
  const grey = new Float32Array(width * height);
  let sum = 0;
  for (let i = 0; i < grey.length; i++) {
    grey[i] = 0.299 * data[4 * i] + 0.587 * data[4 * i + 1] + 0.114 * data[4 * i + 2];
    sum += grey[i];
  }
  const light = sum / grey.length;
  if (light < limits.darkest_ok) return "The photo is too dark. Add light and take it again.";
  if (light > limits.brightest_ok) {
    return "The photo is too bright. Take it again without the flash or away from the lamp.";
  }
  let total = 0, squares = 0, count = 0;
  for (let y = 1; y < height - 1; y++) {
    for (let x = 1; x < width - 1; x++) {
      const i = y * width + x;
      const change = grey[i - 1] + grey[i + 1] + grey[i - width] + grey[i + width] - 4 * grey[i];
      total += change;
      squares += change * change;
      count++;
    }
  }
  const sharpness = (Math.sqrt(squares / count - (total / count) ** 2) / Math.max(light, 1)) * 100;
  if (sharpness < limits.least_sharp_ok) {
    return "The photo is blurred. Hold the phone still, tap the fault to focus and try again.";
  }
  return null;
}

/** The marked places, largest first, and how long the model took in milliseconds. */
export async function look(image) {
  const side = limits.input_side;
  const data = pixels(image, side, side);
  const rgb = new Float32Array(side * side * 3);
  for (let i = 0, j = 0; i < data.length; i += 4) {
    rgb[j++] = data[i];
    rgb[j++] = data[i + 1];
    rgb[j++] = data[i + 2];
  }
  const start = performance.now();
  const input = new Tensor(rgb, [1, side, side, 3]);
  const [output] = await model.run(input);
  input.delete();
  const result = await output.moveTo("wasm");
  const values = result.toTypedArray().slice();
  result.delete();
  const milliseconds = performance.now() - start;

  // One value for "a fault is here" and one for every name, for each place of the map.
  const map = limits.map_side, kinds = limits.names.length;
  const fault = new Float32Array(map * map);
  const names = new Float32Array(map * map * kinds);
  for (let p = 0; p < fault.length; p++) {
    fault[p] = values[p * (kinds + 1)];
    for (let k = 0; k < kinds; k++) names[p * kinds + k] = values[p * (kinds + 1) + 1 + k];
  }
  return { regions: findRegions(fault, names, map, map, limits), milliseconds };
}
