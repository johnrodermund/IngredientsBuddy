// The shared wait panel: counts seconds and says so when a step takes longer than usual.
// A form with data-wait="<panel id>" shows that panel when it is submitted.
export function showWait(id) {
  const panel = document.getElementById(id);
  if (!panel) return;
  panel.hidden = false;
  const counter = panel.querySelector("[data-wait-seconds]");
  const slow = panel.querySelector("[data-wait-slow]");
  const usual = Number(panel.dataset.usual || 20);
  const started = Date.now() - Number(panel.dataset.elapsed || 0) * 1000;
  clearInterval(panel._timer);
  const tick = () => {
    const s = Math.floor((Date.now() - started) / 1000);
    if (counter) counter.textContent = String(s);
    if (slow) slow.hidden = s < usual;
  };
  tick();
  panel._timer = setInterval(tick, 1000);
}

export function hideWait(id) {
  const panel = document.getElementById(id);
  if (!panel) return;
  clearInterval(panel._timer);
  panel.hidden = true;
}

for (const form of document.querySelectorAll("form[data-wait]")) {
  form.addEventListener("submit", (event) => {
    if (event.defaultPrevented || !form.checkValidity()) return;
    showWait(form.dataset.wait);
    for (const b of form.querySelectorAll("button[type=submit]")) b.disabled = true;
  });
}
// Panels already showing (the allergen check's own page) start counting at once.
for (const panel of document.querySelectorAll(".wait:not([hidden])")) showWait(panel.id);
// Back from the next page: the browser may restore this page with the panel still showing.
window.addEventListener("pageshow", (event) => {
  if (!event.persisted) return;
  for (const panel of document.querySelectorAll("form[data-wait]")) {
    hideWait(panel.dataset.wait);
    for (const b of panel.querySelectorAll("button[type=submit]")) b.disabled = false;
  }
});
