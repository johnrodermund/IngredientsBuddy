// Camera barcode scanning. Only the decoded number is sent to the server (via a normal
// navigation to /scan?code=<number>); no image leaves the device and nothing is kept in the browser.
import { hideWait, showWait } from "/static/wait.js";

const FORMATS = ["ean_13", "ean_8", "upc_a", "upc_e"];
const VENDOR = "/static/vendor/barcode-detector/";

const startBtn = document.getElementById("start-scan");
const stopBtn = document.getElementById("stop-scan");
const box = document.getElementById("scanner");
const video = document.getElementById("video");
const statusLine = document.getElementById("scan-status");

let stream = null;
let running = false;

// While the server looks the barcode up (Open Food Facts, then USDA) the browser just waits on
// the next page, so show that something is happening and ignore a second Look up.
const form = document.querySelector("form.typed");
const panel = document.getElementById("looking-up");
let busy = false;

function lookingUp(code) {
  busy = true;
  document.getElementById("looking-code").textContent = code;
  form.hidden = true;
  startBtn.hidden = true;
  form.querySelector("button[type=submit]").disabled = true;
  showWait("looking-up");
}

function ready() {
  busy = false;
  form.hidden = false;
  form.querySelector("button[type=submit]").disabled = false;
  hideWait("looking-up");
  if (cameraWorks) startBtn.hidden = false;
}

form.addEventListener("submit", (event) => {
  const code = form.elements.code.value.trim();
  if (busy) {
    event.preventDefault();
    return;
  }
  if (code && form.checkValidity()) lookingUp(code);
});
// Back from the product page: the browser may restore this page as it was left, panel and all.
window.addEventListener("pageshow", (event) => {
  if (event.persisted) ready();
});

async function makeDetector() {
  if ("BarcodeDetector" in window) {
    try {
      const supported = await window.BarcodeDetector.getSupportedFormats();
      const formats = FORMATS.filter((f) => supported.includes(f));
      if (formats.length) return new window.BarcodeDetector({ formats });
    } catch (_) {
      // fall through to the vendored polyfill
    }
  }
  const mod = await import(VENDOR + "ponyfill.js");
  mod.setZXingModuleOverrides({
    locateFile: (name, prefix) => (name.endsWith(".wasm") ? VENDOR + name : prefix + name),
  });
  return new mod.BarcodeDetector({ formats: FORMATS });
}

// Full screen held in portrait, so tilting the phone to line up the barcode doesn't spin the page.
// Android allows the lock in full screen; iPhones allow neither, and the scanner stays in the page.
async function holdPortrait() {
  try {
    if (box.requestFullscreen) await box.requestFullscreen({ navigationUI: "hide" });
    if (screen.orientation && screen.orientation.lock) await screen.orientation.lock("portrait");
  } catch (_) {
    // not allowed here: the scanner still works, it just turns with the phone
  }
}

function releasePortrait() {
  try {
    if (screen.orientation && screen.orientation.unlock) screen.orientation.unlock();
  } catch (_) {}
  if (document.fullscreenElement && document.exitFullscreen) document.exitFullscreen().catch(() => {});
}

// Ask for sharp video (the browser default is often 640x480) and keep refocusing as the phone moves.
async function sharpen(track) {
  try {
    const caps = track.getCapabilities ? track.getCapabilities() : {};
    if (caps.focusMode && caps.focusMode.includes("continuous")) {
      await track.applyConstraints({ advanced: [{ focusMode: "continuous" }] });
    }
  } catch (_) {}
}

function stop() {
  running = false;
  if (stream) stream.getTracks().forEach((t) => t.stop());
  stream = null;
  video.srcObject = null;
  box.hidden = true;
  startBtn.hidden = false;
  releasePortrait();
}

async function start() {
  statusLine.textContent = "Starting the camera...";
  startBtn.hidden = true;
  box.hidden = false;
  await holdPortrait(); // first, while the tap still counts as the shopper's own action
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: {
        facingMode: { ideal: "environment" },
        width: { ideal: 1920 },
        height: { ideal: 1080 },
      },
      audio: false,
    });
    video.srcObject = stream;
    await sharpen(stream.getVideoTracks()[0]);
    await video.play();
    statusLine.textContent = "Loading the scanner...";
    const detector = await makeDetector();
    statusLine.textContent = "Point the camera at the barcode.";
    running = true;
    while (running) {
      const found = await detector.detect(video).catch(() => []);
      const hit = found.find((b) => /^\d{8,14}$/.test(b.rawValue));
      if (hit) {
        const code = hit.rawValue;
        stop();
        // Through /scan, not straight to /p/: only a scan moves a product up Recent scans.
        lookingUp(code);
        window.location.assign("/scan?code=" + encodeURIComponent(code));
        return;
      }
      await new Promise((r) => setTimeout(r, 150));
    }
  } catch (err) {
    stop();
    statusLine.textContent = "";
    alert("The camera isn't available here. Type the barcode number instead.");
  }
}

const cameraWorks = Boolean(startBtn && navigator.mediaDevices && navigator.mediaDevices.getUserMedia);
if (cameraWorks) {
  startBtn.hidden = false;
  startBtn.addEventListener("click", start);
  stopBtn.addEventListener("click", stop);
  // Leaving full screen (back gesture, Esc) closes the camera rather than leaving it running.
  document.addEventListener("fullscreenchange", () => {
    if (!document.fullscreenElement && !box.hidden) stop();
  });
}
