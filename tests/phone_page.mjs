// The phone page in a real browser: with a connection, without one, and with a bad one.
// Needs the running app, Chrome, and once: npm install --no-save playwright-core@1.64.0
// Run it from the project folder: node tests/phone_page.mjs
// It sends photos, so the ERP has a few more drafts afterwards.
import { readdirSync } from "node:fs";
import { chromium } from "playwright-core";

const PAGE = "http://localhost:8005/phone/";
const PATIENCE = { timeout: 30_000 };
const photos = readdirSync("checks/photos").map((name) => `checks/photos/${name}`);
const browser = await chromium.launch({ channel: "chrome" });
const context = await browser.newContext({ viewport: { width: 375, height: 812 }, hasTouch: true });
const page = await context.newPage();
// The page tries again every minute. Nobody wants to wait that long here.
await page.addInitScript(() => {
  const real = window.setInterval;
  window.setInterval = (work, ms) => real(work, ms === 60_000 ? 1000 : ms);
});

async function step(name, work) {
  try {
    await work();
    console.log(`ok    ${name}`);
  } catch (error) {
    console.log(`FAIL  ${name}\n${error.message}`);
    await browser.close();
    process.exit(1); // the later steps build on this one
  }
}
const shows = (id, words) => page.locator(id).filter({ hasText: words }).waitFor(PATIENCE);
async function look(photo) {
  await page.locator("#camera:enabled").waitFor(PATIENCE);
  await page.locator("#camera").setInputFiles(photo);
  await shows("#detail", "Looked at on this phone");
}
async function send({ roll }) {
  await page.locator("#roll").fill(String(roll));
  await page.locator("#metre").fill("14.5");
  await page.getByRole("button", { name: "Send to the ERP" }).click();
}

// This phone's list of lots is an old one: it still allows rolls that don't exist.
await page.route("**/api/lots", async (route) => {
  const lots = await (await route.fetch()).json();
  await route.fulfill({ json: lots.map((lot) => ({ ...lot, rolls: 999 })) });
});
await step("it opens, and stores itself for later", async () => {
  await page.goto(PAGE);
  await shows("#state", "Also works without internet");
});
await page.unroute("**/api/lots");
await step("it looks at a photo and sends it", async () => {
  await look(photos[0]);
  await send({ roll: 1 });
  await shows("#waiting-title", "1 photo sent");
});

await context.setOffline(true);
await step("without a connection it opens, looks at photos and keeps them", async () => {
  await page.reload();
  await shows("#state", "No internet");
  await look(photos[1]);
  await send({ roll: 1 });
  await look(photos[2]);
  await send({ roll: 999 });
  await shows("#waiting-title", "2 photos waiting");
});
await step("they still wait after closing the page", async () => {
  await page.reload();
  await shows("#waiting-title", "2 photos waiting");
});
await context.setOffline(false);
await step("back online it sends one and shows why the ERP refuses the other", async () => {
  await shows("#waiting-title", "1 photo waiting");
  await shows("#waiting-list small", /roll/i);
  await page.getByRole("button", { name: "Delete" }).click();
  await page.locator("#waiting").waitFor({ state: "hidden", ...PATIENCE });
});

await page.route("**/api/inspections", (route) => route.abort());
await step("when the ERP can't be reached, the photo waits", async () => {
  await look(photos[0]);
  await send({ roll: 1 });
  await shows("#waiting-title", "1 photo waiting");
});
let uploads = 0;
await page.unroute("**/api/inspections");
await page.route("**/api/inspections", async (route) => {
  uploads++;
  await new Promise((resolve) => setTimeout(resolve, 3000));
  await route.continue();
});
await step("it tries again by itself, and starts a slow upload only once", async () => {
  await shows("#waiting-title", "1 photo sent");
  if (uploads !== 1) throw new Error(`${uploads} uploads for one photo`);
});
await page.route("**/api/lots", () => {}); // never answers
await step("when the ERP doesn't answer, the last list of lots is there at once", async () => {
  await page.reload();
  await look(photos[1]);
  await page.locator("#lot").selectOption({ index: 1 }, { timeout: 3000 });
});
await step("it says so when a file isn't a photo", async () => {
  const buffer = Buffer.from("not a photo");
  await page.locator("#camera").setInputFiles({ name: "a.jpg", mimeType: "image/jpeg", buffer });
  await shows("#problem", "can't be read as a photo");
});
await step("it says so when the model can't be loaded", async () => {
  const fresh = await (await browser.newContext({ serviceWorkers: "block" })).newPage();
  await fresh.route("**/phone.tflite", (route) => route.abort());
  await fresh.goto(PAGE);
  await fresh.locator("#state").filter({ hasText: "can't be loaded" }).waitFor(PATIENCE);
  await fresh.locator("#camera:disabled").waitFor(PATIENCE);
});
await browser.close();
