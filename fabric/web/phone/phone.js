// The phone page: take a photo, see the fault marked, send it to the ERP now or later.
import { getReady, limits, look, problemWith } from "./look.js";
import { edges } from "./regions.js";
import { forget, keep, sendAll, waiting } from "./waiting.js";

const $ = (id) => document.getElementById(id);
let current = null; // the photo on the screen, not yet handed over
let ready = false; // is the model loaded?
let kept = false; // is everything stored that the page needs without internet?
let sending = false;

function say(text) {
  $("problem").textContent = text ?? "";
  $("problem").hidden = !text;
}

function showState() {
  if (!ready) return; // the line still says "Getting ready…", or why it can't start
  if (!navigator.onLine) $("state").textContent = "No internet. Photos wait on this phone.";
  else $("state").textContent = kept ? "Ready. Also works without internet." : "Ready.";
}

/** Everything this page has loaded goes into the browser's storage, for use without internet.
 *  The page only says so once sw.js answers that all of it is there. */
async function keepForOffline() {
  try {
    await navigator.serviceWorker.register("sw.js");
    const { active } = await navigator.serviceWorker.ready;
    const here = new URL("./", location.href).href;
    const loaded = performance.getEntriesByType("resource").map((entry) => entry.name);
    const line = new MessageChannel();
    const answer = new Promise((resolve) => (line.port1.onmessage = resolve));
    active.postMessage([here, ...loaded].filter((url) => url.startsWith(here)), [line.port2]);
    kept = (await answer).data;
    showState();
  } catch (error) {
    console.warn("This browser can't keep the page for use without internet.", error);
  }
}

// --- Lots ---------------------------------------------------------------------------------------

const storedLots = () => JSON.parse(localStorage.getItem("lots") ?? "[]");

/** The list from last time at once, and the new one as soon as the ERP answers. */
async function showLots() {
  fillLots(storedLots());
  try {
    const answer = await fetch("/api/lots");
    if (!answer.ok) return;
    localStorage.setItem("lots", await answer.text());
  } catch {
    return; // no connection
  }
  fillLots(storedLots());
}

function fillLots(lots) {
  $("place").hidden = !lots.length;
  $("no-erp").hidden = Boolean(lots.length);
  const chosen = $("lot").value || localStorage.getItem("lot");
  $("lot").replaceChildren(...lots.map((lot) => new Option(`${lot.number}, ${lot.cloth}`, lot.id)));
  if (lots.some((lot) => String(lot.id) === chosen)) $("lot").value = chosen;
  limitPlace();
}

function limitPlace() {
  const lot = storedLots().find((one) => String(one.id) === $("lot").value);
  if (!lot) return;
  $("roll").max = lot.rolls;
  $("metre").max = lot.metres_per_roll;
}

// --- One photo ----------------------------------------------------------------------------------

function show(image, regions) {
  const scale = Math.min(1, 1200 / Math.max(image.width, image.height));
  const canvas = $("photo");
  canvas.width = Math.round(image.width * scale);
  canvas.height = Math.round(image.height * scale);
  const pen = canvas.getContext("2d");
  pen.drawImage(image, 0, 0, canvas.width, canvas.height);
  pen.lineJoin = "round";
  const map = limits.map_side;
  const outline = new Path2D();
  for (const region of regions) {
    for (const loop of edges(region.places, map, map)) {
      loop.forEach(([x, y], i) => {
        const point = [(x / map) * canvas.width, (y / map) * canvas.height];
        if (i) outline.lineTo(...point);
        else outline.moveTo(...point);
      });
      outline.closePath();
    }
  }
  const thick = Math.max(canvas.width, canvas.height) / 200;
  for (const [colour, width] of [["#0b1428", 2.4 * thick], ["#f2b84b", 1.2 * thick]]) {
    pen.strokeStyle = colour;
    pen.lineWidth = width;
    pen.stroke(outline);
  }
}

/** The copy that is kept and sent. The ERP saves photos at this size as well, so nothing is lost,
 *  but it is much quicker to send. It also leaves out hidden details, such as the place. */
function smaller(image) {
  const scale = Math.min(1, 1600 / Math.max(image.width, image.height));
  const canvas = new OffscreenCanvas(Math.round(image.width * scale), Math.round(image.height * scale));
  const pen = canvas.getContext("2d");
  pen.imageSmoothingQuality = "high";
  pen.drawImage(image, 0, 0, canvas.width, canvas.height);
  return canvas.convertToBlob({ type: "image/jpeg", quality: 0.92 });
}

async function inspect(file) {
  say(null);
  $("result").hidden = true;
  let image;
  try {
    image = await createImageBitmap(file);
  } catch {
    say("This file can't be read as a photo.");
    return;
  }
  const trouble = problemWith(image);
  if (trouble) {
    say(trouble);
    return;
  }
  const { regions, milliseconds } = await look(image);
  show(image, regions);
  const first = regions[0];
  if (!first) {
    $("answer").textContent = "No fault found";
    $("detail").textContent = "If you see one, send the photo anyway: a colleague can mark it.";
  } else if (first.nameCertainty >= limits.name_from) {
    $("answer").textContent = limits.labels[first.name];
    $("detail").textContent = `${Math.round(first.nameCertainty * 100)}% sure.`;
  } else {
    $("answer").textContent = "A fault, but which one?";
    $("detail").textContent = "The phone isn't sure. The ERP looks again, and a person decides.";
  }
  $("detail").textContent += ` Looked at on this phone in ${Math.round(milliseconds)} ms.`;
  current = { photo: await smaller(image), taken_at: new Date().toISOString() };
  $("result").hidden = false;
}

// --- Waiting photos -----------------------------------------------------------------------------

async function showWaiting(sent = 0) {
  const items = await waiting();
  $("waiting").hidden = !items.length && !sent;
  const photos = (n) => (n === 1 ? "1 photo" : `${n} photos`);
  $("waiting-title").textContent = items.length
    ? `${photos(items.length)} waiting on this phone`
    : `${photos(sent)} sent to the ERP`;
  $("waiting-list").replaceChildren(
    ...items.map((item) => {
      const row = document.createElement("li");
      const text = document.createElement("span");
      text.textContent = `${item.lot}, roll\u00a0${item.roll}, ${item.metre}\u00a0m`;
      if (item.problem) {
        const problem = document.createElement("small");
        problem.textContent = item.problem;
        text.append(problem);
      }
      const remove = document.createElement("button");
      remove.textContent = "Delete";
      remove.addEventListener("click", async () => {
        await forget(item.id);
        await showWaiting();
      });
      row.append(text, remove);
      return row;
    }),
  );
}

async function send() {
  showState();
  await showWaiting();
  if (sending || !navigator.onLine) return; // a slow upload isn't started a second time
  sending = true;
  try {
    await showWaiting(await sendAll());
  } finally {
    sending = false;
  }
}

$("place").addEventListener("submit", async (event) => {
  event.preventDefault();
  if (!current) return;
  await keep({
    ...current,
    id: crypto.randomUUID(),
    lot_id: $("lot").value,
    lot: $("lot").selectedOptions[0].text,
    roll: $("roll").value,
    metre: $("metre").value,
  });
  localStorage.setItem("lot", $("lot").value);
  current = null;
  $("result").hidden = true;
  await send();
});
$("lot").addEventListener("change", limitPlace);
$("camera").addEventListener("change", async () => {
  const [file] = $("camera").files;
  $("camera").value = ""; // so that the same photo can be chosen again
  if (!file) return;
  $("take-text").textContent = "Looking at the photo…";
  try {
    await inspect(file);
  } catch (error) {
    console.error(error);
    say("Something went wrong with this photo. Load the page again and take it once more.");
  } finally {
    $("take-text").textContent = "Take another photo";
  }
});
window.addEventListener("online", () => Promise.all([showLots(), send()]));
// The ERP can be out of reach although the phone has a connection: try again every minute.
setInterval(async () => (await waiting()).length && (await send()), 60_000);
window.addEventListener("offline", showState);

try {
  await getReady();
  ready = true;
  $("camera").disabled = false;
  $("take").removeAttribute("aria-disabled");
  showState();
} catch (error) {
  console.error(error);
  $("state").textContent = "The model can't be loaded. Check the connection, or use a newer Chrome.";
}
await Promise.all([showLots(), send(), keepForOffline()]);
