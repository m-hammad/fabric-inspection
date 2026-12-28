// Small helpers for the pages; everything else is HTMX.

// Choosing another person reloads the page as that person.
document.querySelectorAll("[data-submit-on-change]").forEach((select) => {
  select.addEventListener("change", () => select.form.submit());
});

// The roll and the metre can't lie outside the chosen lot. (The server checks this again.)
const lot = document.getElementById("lot");
if (lot?.options.length) {
  const limit = () => {
    const { rolls, metres } = lot.selectedOptions[0].dataset;
    document.getElementById("roll").max = rolls;
    document.getElementById("metre").max = metres;
  };
  lot.addEventListener("change", limit);
  limit();
}

// Another fault usually means other work. A person can still choose something else.
document.addEventListener("change", ({ target }) => {
  const usual = target.selectedOptions?.[0]?.dataset.work;
  const work = target.form?.querySelector("[name=work]");
  if (usual && work) work.value = usual;
});

// A new request clears the last problem.
document.body.addEventListener("htmx:beforeRequest", () => {
  document.getElementById("problem")?.replaceChildren();
});

// Drag a box around a fault that the model missed.
let drag = null;

function place(event) {
  const area = drag.svg.getBoundingClientRect();
  const share = (value, start, size) => Math.min(1, Math.max(0, (value - start) / size));
  return [share(event.clientX, area.left, area.width), share(event.clientY, area.top, area.height)];
}

document.addEventListener("pointerdown", (event) => {
  const cloth = event.target.closest(".can-draw .cloth");
  if (!cloth || event.button) return;
  event.preventDefault();
  const svg = cloth.querySelector("svg");
  svg.querySelectorAll(".new").forEach((old) => old.remove());
  const boxes = ["casing new", "drawn new"].map((name) => {
    const box = document.createElementNS("http://www.w3.org/2000/svg", "rect");
    box.setAttribute("class", name);
    return svg.appendChild(box);
  });
  drag = { svg, boxes, field: cloth.closest("article").querySelector("[name=box]") };
  drag.start = place(event);
});

document.addEventListener("pointermove", (event) => {
  if (!drag) return;
  const end = place(event);
  const [left, right] = [drag.start[0], end[0]].sort((a, b) => a - b);
  const [top, bottom] = [drag.start[1], end[1]].sort((a, b) => a - b);
  const { width, height } = drag.svg.viewBox.baseVal;
  for (const box of drag.boxes) {
    box.setAttribute("x", left * width);
    box.setAttribute("y", top * height);
    box.setAttribute("width", (right - left) * width);
    box.setAttribute("height", (bottom - top) * height);
  }
  const drawn = right - left > 0.005 && bottom - top > 0.005;
  drag.field.value = drawn ? [left, top, right, bottom].map((v) => v.toFixed(4)).join(",") : "";
});

for (const name of ["pointerup", "pointercancel"]) {
  document.addEventListener(name, () => (drag = null));
}
