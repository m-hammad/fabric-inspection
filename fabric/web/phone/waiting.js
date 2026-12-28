// Photos that wait for a connection. They are kept in the phone's own storage (IndexedDB), so
// closing the page or restarting the phone doesn't lose them.

function open() {
  return new Promise((resolve, reject) => {
    const request = indexedDB.open("fabric", 1);
    request.onupgradeneeded = () => request.result.createObjectStore("waiting", { keyPath: "id" });
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error);
  });
}

async function use(mode, work) {
  const database = await open();
  try {
    return await new Promise((resolve, reject) => {
      const transaction = database.transaction("waiting", mode);
      const request = work(transaction.objectStore("waiting"));
      transaction.oncomplete = () => resolve(request.result);
      transaction.onerror = transaction.onabort = () => reject(transaction.error);
    });
  } finally {
    database.close();
  }
}

export const keep = (item) => use("readwrite", (store) => store.put(item));
export const forget = (id) => use("readwrite", (store) => store.delete(id));
export const waiting = async () =>
  (await use("readonly", (store) => store.getAll())).sort((a, b) => a.taken_at.localeCompare(b.taken_at));

/** Sends every waiting photo. Each has its own id, so sending one twice doesn't record it twice. */
export async function sendAll() {
  let sent = 0;
  let item;
  // Reads the list again after each photo: a new one may have been added during a slow upload.
  // Photos that the ERP has refused stay where they are: a person has to look.
  while ((item = (await waiting()).find((one) => !one.problem))) {
    const form = new FormData();
    for (const name of ["id", "lot_id", "roll", "metre", "taken_at"]) form.append(name, item[name]);
    form.append("photo", item.photo, "photo.jpg");
    let answer;
    try {
      answer = await fetch("/api/inspections", { method: "POST", body: form });
    } catch {
      break; // no connection: everything else would fail as well
    }
    if (answer.ok) {
      await forget(item.id);
      sent++;
    } else if (answer.status === 422) {
      const { detail } = await answer.json();
      await keep({ ...item, problem: typeof detail === "string" ? detail : "The ERP refused it." });
    } else {
      break; // the ERP has a problem of its own: try again later
    }
  }
  return sent;
}
