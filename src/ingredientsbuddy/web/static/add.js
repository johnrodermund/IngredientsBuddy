// Add a product from label photos: crop on the phone, read on the server, check, save.
// Text from the label reader is only ever placed with textContent / .value (never parsed as HTML).
// Cropping re-encodes through a canvas, which also drops EXIF data (such as location).
import { hideWait, showWait } from "/static/wait.js";

const MAX_SIDE = 1600;
const QUALITY = 0.85;
// The crop preview is at most this share of the screen height, so a tall label photo never fills
// the screen: there is always page above, below and beside it to scroll with.
const PREVIEW_MAX_HEIGHT = 0.5;
const UNREAD = "[?]";

const app = document.getElementById("add-app");
const code = app.dataset.code;
const categories = JSON.parse(document.getElementById("categories").textContent || "[]");
const consent = document.getElementById("consent");
const readBtn = document.getElementById("read-btn");
const status = document.getElementById("read-status");
const form = document.getElementById("check-form");
const saveBtn = document.getElementById("save-btn");
const warning = document.getElementById("unread-warning");
const steps = new Map(); // role -> { img, crop: {x, y, w, h} }

app.hidden = false;

function fullCrop(img) {
  return { x: 0, y: 0, w: img.naturalWidth, h: img.naturalHeight };
}

function draw(canvas, step) {
  const { img, crop } = step;
  const fit = Math.min(
    1,
    (canvas.parentElement.clientWidth || 320) / img.naturalWidth,
    (window.innerHeight * PREVIEW_MAX_HEIGHT) / img.naturalHeight,
  );
  // Draw at the screen's pixel density (a phone has 2-3 pixels per CSS pixel), or it looks blurry.
  const dpr = window.devicePixelRatio || 1;
  const scale = Math.min(1, fit * dpr);
  canvas.style.width = Math.round(img.naturalWidth * fit) + "px";
  canvas.style.height = Math.round(img.naturalHeight * fit) + "px";
  canvas.width = Math.round(img.naturalWidth * scale);
  canvas.height = Math.round(img.naturalHeight * scale);
  canvas.dataset.scale = String(scale);
  const ctx = canvas.getContext("2d");
  ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
  ctx.fillStyle = "rgba(0, 0, 0, 0.45)";
  const [x, y, w, h] = [crop.x, crop.y, crop.w, crop.h].map((v) => v * scale);
  ctx.fillRect(0, 0, canvas.width, y);
  ctx.fillRect(0, y + h, canvas.width, canvas.height - y - h);
  ctx.fillRect(0, y, x, h);
  ctx.fillRect(x + w, y, canvas.width - x - w, h);
  ctx.strokeStyle = "#fff";
  ctx.lineWidth = 2 * (canvas.width / parseFloat(canvas.style.width));
  ctx.strokeRect(x, y, w, h);
}

function setUpStep(section) {
  const role = section.dataset.role;
  const input = section.querySelector("input[type=file]");
  const box = section.querySelector(".crop");
  const canvas = box.querySelector("canvas");
  let start = null;

  input.addEventListener("change", () => {
    const file = input.files && input.files[0];
    if (!file) return;
    const img = new Image();
    const url = URL.createObjectURL(file);
    img.onload = () => {
      URL.revokeObjectURL(url);
      steps.set(role, { img, crop: fullCrop(img) });
      box.hidden = false;
      draw(canvas, steps.get(role));
      updateReadButton();
    };
    img.src = url;
  });

  const point = (e) => {
    const rect = canvas.getBoundingClientRect();
    const scale = Number(canvas.dataset.scale) * (canvas.width / rect.width || 1);
    return { x: (e.clientX - rect.left) * (canvas.width / rect.width) / Number(canvas.dataset.scale),
             y: (e.clientY - rect.top) * (canvas.height / rect.height) / Number(canvas.dataset.scale),
             scale };
  };
  canvas.addEventListener("pointerdown", (e) => {
    if (!steps.has(role)) return;
    canvas.setPointerCapture(e.pointerId);
    start = point(e);
  });
  canvas.addEventListener("pointermove", (e) => {
    if (!start) return;
    const step = steps.get(role);
    const p = point(e);
    const x = Math.max(0, Math.min(start.x, p.x));
    const y = Math.max(0, Math.min(start.y, p.y));
    const w = Math.min(step.img.naturalWidth, Math.max(start.x, p.x)) - x;
    const h = Math.min(step.img.naturalHeight, Math.max(start.y, p.y)) - y;
    if (w > 10 && h > 10) step.crop = { x, y, w, h };
    draw(canvas, step);
  });
  const end = () => { start = null; };
  canvas.addEventListener("pointerup", end);
  canvas.addEventListener("pointercancel", end);
  box.querySelector(".reset").addEventListener("click", () => {
    const step = steps.get(role);
    if (!step) return;
    step.crop = fullCrop(step.img);
    draw(canvas, step);
  });
}

document.querySelectorAll(".photo-step").forEach(setUpStep);

function updateReadButton() {
  readBtn.disabled = !(consent.checked && steps.has("ingredients"));
}
consent.addEventListener("change", updateReadButton);

function cropBlob(step) {
  const { img, crop } = step;
  const k = Math.min(1, MAX_SIDE / Math.max(crop.w, crop.h));
  const canvas = document.createElement("canvas");
  canvas.width = Math.max(1, Math.round(crop.w * k));
  canvas.height = Math.max(1, Math.round(crop.h * k));
  canvas.getContext("2d").drawImage(img, crop.x, crop.y, crop.w, crop.h, 0, 0, canvas.width, canvas.height);
  return new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", QUALITY));
}

function fillCategories(selected) {
  const select = form.elements.category_tag;
  for (const [tag, label] of categories) {
    const option = document.createElement("option");
    option.value = tag;
    option.textContent = label;
    if (tag === selected) option.selected = true;
    select.appendChild(option);
  }
}

function setValue(name, value) {
  if (form.elements[name] && value !== null && value !== undefined) form.elements[name].value = String(value);
}

function checkUnread() {
  const has = form.elements.ingredients_text.value.includes(UNREAD);
  warning.hidden = !has;
  saveBtn.disabled = has;
}

readBtn.addEventListener("click", async () => {
  readBtn.disabled = true;
  status.textContent = "";
  showWait("read-wait");
  const body = new FormData();
  for (const [role, step] of steps) {
    const blob = await cropBlob(step);
    if (blob) body.append(role, blob, `${role}.jpg`);
  }
  let response;
  try {
    response = await fetch(`/add/${encodeURIComponent(code)}/read`, { method: "POST", body });
  } catch {
    hideWait("read-wait");
    status.textContent = "We couldn't reach the server. Please try again.";
    updateReadButton();
    return;
  }
  let data = {};
  try { data = await response.json(); } catch { /* not JSON */ }
  hideWait("read-wait");
  if (!response.ok) {
    status.textContent = data.error || "Something went wrong. Please try again.";
    updateReadButton();
    return;
  }
  const r = data.reading;
  setValue("token", data.token);
  setValue("name", r.product_name);
  setValue("brand", r.brand);
  setValue("size_text", r.size_text);
  setValue("ingredients_text", r.ingredients_text);
  setValue("serving_size_g", r.serving_size_g);
  for (const [key, value] of Object.entries(r.nutrition || {})) setValue(key, value);
  fillCategories(r.category_tag);
  steps.clear(); // the photos are no longer needed on this page either
  status.textContent = "Done. Please check the details below.";
  form.hidden = false;
  checkUnread();
  form.scrollIntoView({ behavior: "smooth" });
});

form.elements.ingredients_text.addEventListener("input", checkUnread);
form.addEventListener("submit", () => { saveBtn.disabled = true; }); // one tap, one submission
