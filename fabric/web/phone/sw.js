// Answers this page's own requests from the browser's storage, so it opens without internet.
// VERSION is made from the page's files by `fabric phone-stamp`. When it changes, phones fetch
// the new page and the new model first, and only then throw the old ones away.
const VERSION = "fabric-phone-85aa3f6cd041";
const ours = async () => (await caches.keys()).filter((name) => name.startsWith("fabric-phone-"));

/** Stores these files, and says whether all of them are there now. */
async function keep(urls) {
  const cache = await caches.open(VERSION);
  let complete = true;
  for (const url of new Set(urls)) {
    if (await cache.match(url)) continue;
    const answer = await fetch(new Request(url, { cache: "reload" }));
    if (answer.ok) await cache.put(url, answer);
    else complete = false;
  }
  return complete;
}

self.addEventListener("install", (event) => {
  event.waitUntil(
    (async () => {
      const urls = [];
      for (const name of await ours()) {
        for (const request of await (await caches.open(name)).keys()) urls.push(request.url);
      }
      await keep(urls);
      await self.skipWaiting();
    })(),
  );
});

self.addEventListener("activate", (event) => {
  event.waitUntil(
    (async () => {
      for (const name of await ours()) if (name !== VERSION) await caches.delete(name);
      await self.clients.claim();
    })(),
  );
});

// The page tells which files it has loaded: the browser decides which runtime version it needs.
self.addEventListener("message", (event) => {
  event.waitUntil(keep(event.data).then((complete) => event.ports[0].postMessage(complete)));
});

self.addEventListener("fetch", (event) => {
  const { request } = event;
  if (request.method !== "GET" || !request.url.startsWith(self.registration.scope)) return;
  event.respondWith(
    (async () => {
      const cache = await caches.open(VERSION);
      return (await cache.match(request, { ignoreSearch: true })) ?? fetch(request);
    })(),
  );
});
