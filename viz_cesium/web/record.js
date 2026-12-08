// Frame-by-frame video capture, for viz_cesium/record_video.py. Does nothing unless the URL has
// ?record=FRACTION (where in the clock span to start, 0.5 = the second half); &fps= and &speed=
// (simulated seconds per video second) are optional. For each frame it sets the clock, renders both
// views until their imagery and terrain have loaded, draws them with the header into one 1920x1080
// picture and posts its raw RGBA pixels to the recording server, which pipes them into ffmpeg
// (encoding a PNG in the browser takes about a second a frame; raw pixels take milliseconds).
"use strict";

const RECORD = new URLSearchParams(location.search);
if (RECORD.has("record")) document.documentElement.classList.add("recording");

window.addEventListener("load", () => {
  if (!RECORD.has("record")) return;
  const fromFraction = Number(RECORD.get("record") || 0.5);
  const fps = Number(RECORD.get("fps") || 30);
  const speed = Number(RECORD.get("speed") || PLAYBACK_SPEED);
  const hold = Number(RECORD.get("hold") ?? 3); // video seconds kept after the breakup: nothing moves after it
  const WIDTH = 1920, HEIGHT = 1080, HEADER = 114, GAP = 8;
  const VIEW_WIDTH = (WIDTH - GAP) / 2, VIEW_HEIGHT = HEIGHT - HEADER;

  const dtSpan = Cesium.JulianDate.secondsDifference(stop, start);
  const dtFirst = fromFraction * dtSpan;
  const dtLast = Math.min(dtSpan, tNatural + hold * speed);
  const nFrames = Math.floor((dtLast - dtFirst) * fps / speed) + 1;
  const picture = document.createElement("canvas");
  picture.width = WIDTH;
  picture.height = HEIGHT;
  const ctx = picture.getContext("2d", { willReadFrequently: true });
  const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
  const status = document.getElementById("hud");

  async function renderUntilLoaded() {
    for (let k = 0; k < 600; k += 1) { // at most about 10 s of tile loading per frame
      track.render(); // ticks the clock: the HUD, debris and the landing-zone clock follow
      zone.render();
      if (k >= 2 && track.scene.globe.tilesLoaded && zone.scene.globe.tilesLoaded) return;
      await sleep(16);
    }
  }

  // Text with "Ec" drawn as E with a subscript c.
  function drawText(text, x, y, size, color, weight = "") {
    ctx.fillStyle = color;
    const parts = text.split(/(?<=\bE)(?=c\b)/);
    parts.forEach((part, k) => {
      if (k > 0) {
        ctx.font = `${weight} ${Math.round(size * 0.7)}px system-ui, sans-serif`;
        ctx.fillText("c", x, y + size * 0.25);
        x += ctx.measureText("c").width;
        part = part.slice(1);
      }
      ctx.font = `${weight} ${size}px system-ui, sans-serif`;
      ctx.fillText(part, x, y);
      x += ctx.measureText(part).width;
    });
  }

  function drawView(viewer, x, caption) {
    ctx.drawImage(viewer.canvas, x, HEADER, VIEW_WIDTH, VIEW_HEIGHT);
    ctx.font = "20px system-ui, sans-serif";
    const width = ctx.measureText(caption).width + 20;
    ctx.fillStyle = "rgba(0, 0, 0, 0.55)";
    ctx.fillRect(x + 12, HEADER + 12, width, 32);
    ctx.fillStyle = "#e8e8e8";
    ctx.fillText(caption, x + 22, HEADER + 35);
    // The data attribution, which the page shows as HTML (Cesium's credit bar is not in the canvas).
    const credits = ION_TOKEN
      ? "CesiumJS · Cesium ion · Imagery: Bing Maps, © Microsoft · Terrain: Cesium World Terrain"
      : "CesiumJS · Imagery: Natural Earth II";
    ctx.font = "13px system-ui, sans-serif";
    ctx.fillStyle = "rgba(0, 0, 0, 0.55)";
    ctx.fillRect(x, HEIGHT - 22, VIEW_WIDTH, 22);
    ctx.fillStyle = "#c8c8c8";
    ctx.fillText(credits, x + 8, HEIGHT - 6, VIEW_WIDTH - 16);
  }

  function compose() {
    ctx.fillStyle = "#0b0e14";
    ctx.fillRect(0, 0, WIDTH, HEIGHT);
    drawText(document.querySelector("h1").innerText, 24, 40, 28, "#e8e8e8", "600");
    const [head, risk] = status.innerText.split("\n");
    drawText(head, 24, 74, 21, "#e8e8e8");
    drawText(risk || "", 24, 102, 21, "#ffb37a");
    drawView(track, 0, "Following the vehicle");
    drawView(zone, VIEW_WIDTH + GAP, "Over the landing zone");
  }

  const POST_TRIES = 5;

  async function post(path, body) {
    for (let attempt = 1; ; attempt += 1) {
      try {
        const response = await fetch(path, { method: "POST", body });
        if (response.ok) return;
        if (attempt >= POST_TRIES) throw new Error(`${path}: ${response.status}`);
      } catch (error) {
        if (attempt >= POST_TRIES) throw error;
      }
      await new Promise((resolve) => setTimeout(resolve, 500 * attempt));
    }
  }

  async function record() {
    [track, zone].forEach((viewer) => { viewer.useDefaultRenderLoop = false; viewer.resize(); });
    track.clock.shouldAnimate = false;
    await post("/record/start", JSON.stringify({ n_frames: nFrames, fps, width: WIDTH, height: HEIGHT }));
    for (let j = 0; j < nFrames; j += 1) {
      track.clock.currentTime = atTime(dtFirst + j * speed / fps);
      await renderUntilLoaded();
      compose();
      await post(`/record/frame/${j}`, ctx.getImageData(0, 0, WIDTH, HEIGHT).data);
      document.title = `recording ${j + 1}/${nFrames}`;
    }
    await post("/record/done", "");
    document.title = "recording done";
  }

  setTimeout(() => record().catch((error) => { document.title = `recording failed: ${error.message}`; }), 2000);
});
