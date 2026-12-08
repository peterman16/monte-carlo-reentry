// Two Cesium views of one reentry, on one clock: a camera following the vehicle, and a
// camera parked over the landing zone. Both show, for "the vehicle breaks up right now",
// where its hazardous debris would land (orange) and the ellipse holding 97% of it (red),
// morphing smoothly between the computed breakup times. Data: sweep_data.js (window.SWEEP),
// written by viz_cesium/export_sweep.py.
"use strict";

const DATA = window.SWEEP;
const META = DATA.meta;
const FRAMES = DATA.frames;
const PLAYBACK_SPEED = 20; // simulated seconds per real second
const COLOR_DEBRIS = Cesium.Color.fromCssColorString("#ff8c3a");
const COLOR_ELLIPSE = Cesium.Color.fromCssColorString("#e0302a");
const COLOR_TRACK = Cesium.Color.fromCssColorString("#d8d8d8");

const start = Cesium.JulianDate.fromIso8601(META.epoch_burn_utc);
const atTime = (dt) => Cesium.JulianDate.addSeconds(start, dt, new Cesium.JulianDate());
const secondsAfterBurn = (time) => Cesium.JulianDate.secondsDifference(time, start);
const tNatural = FRAMES[FRAMES.length - 1].t; // the vehicle is gone after its natural breakup
const stop = atTime(META.dt_flight + 120);

// With a Cesium ion token (config.js): Bing satellite imagery, world terrain and city lights at
// night. Without one: the NaturalEarthII imagery shipped with Cesium, no account needed.
const ION_TOKEN = window.CESIUM_ION_TOKEN || "";
const ION_ASSET_EARTH_AT_NIGHT = 3812; // NASA Black Marble city lights, on Cesium ion
if (ION_TOKEN) Cesium.Ion.defaultAccessToken = ION_TOKEN;

function makeViewer(container, withControls) {
  const viewer = new Cesium.Viewer(container, {
    baseLayer: ION_TOKEN
      ? Cesium.ImageryLayer.fromWorldImagery()
      : Cesium.ImageryLayer.fromProviderAsync(
        Cesium.TileMapServiceImageryProvider.fromUrl(Cesium.buildModuleUrl("Assets/Textures/NaturalEarthII"))),
    terrain: ION_TOKEN ? Cesium.Terrain.fromWorldTerrain() : undefined,
    baseLayerPicker: false, geocoder: false, homeButton: false, sceneModePicker: false,
    navigationHelpButton: false, infoBox: false, selectionIndicator: false,
    animation: withControls, timeline: withControls, fullscreenButton: withControls,
    shouldAnimate: false,
  });
  const globe = viewer.scene.globe;
  // Sunlight from the clock's real UTC time. Cesium normally fades lighting out once the camera is
  // closer than 10,000 km; both cameras are closer than that, so keep it on at every distance.
  globe.lightingFadeOutDistance = 1;
  globe.lightingFadeInDistance = 2;
  globe.dynamicAtmosphereLighting = true;
  globe.dynamicAtmosphereLightingFromSun = true;
  globe.depthTestAgainstTerrain = false; // the ground track and ellipse sit at height 0, never hidden by hills
  viewer.scene.skyAtmosphere.show = true;
  // Without city lights, Cesium's night fade keeps the dark side dim, not black, so the coast stays visible.
  let nightLights = null;
  if (ION_TOKEN) {
    // City lights, if the token's account has the Earth at Night asset (added from ion's Asset Depot).
    Cesium.IonImageryProvider.fromAssetId(ION_ASSET_EARTH_AT_NIGHT).then((provider) => {
      nightLights = viewer.imageryLayers.addImageryProvider(provider);
      nightLights.dayAlpha = 0.0; // only on the dark side
      nightLights.nightAlpha = 1.0;
      nightLights.show = globe.enableLighting;
      // City lights need full night at every distance; the ground atmosphere would then turn the
      // night side black, so it goes.
      globe.nightFadeOutDistance = 1;
      globe.nightFadeInDistance = 2;
      globe.showGroundAtmosphere = false;
    }).catch(() => {
      console.info(`No city lights: add "Earth at Night" (asset ${ION_ASSET_EARTH_AT_NIGHT}) to your Cesium ion assets`);
    });
  }
  viewer.setSunlight = (on) => {
    globe.enableLighting = on;
    if (nightLights) nightLights.show = on;
  };
  viewer.setSunlight(true);
  return viewer;
}

// --- one clock, driven by the left view ---------------------------------------------------
const track = makeViewer("trackView", true);
const zone = makeViewer("zoneView", false);
Object.assign(track.clock, {
  startTime: start.clone(), stopTime: stop.clone(), currentTime: start.clone(),
  clockRange: Cesium.ClockRange.LOOP_STOP, multiplier: PLAYBACK_SPEED,
});
track.timeline.zoomTo(start, stop);
zone.clock.shouldAnimate = false;
track.clock.onTick.addEventListener((clock) => { zone.clock.currentTime = clock.currentTime.clone(); });

// --- vehicle: interpolated through the nominal samples ----------------------------------------
const vehiclePosition = new Cesium.SampledPositionProperty();
vehiclePosition.setInterpolationOptions({
  interpolationDegree: 5, interpolationAlgorithm: Cesium.LagrangePolynomialApproximation,
});
DATA.vehicle.t.forEach((dt, k) => {
  vehiclePosition.addSample(atTime(dt),
    Cesium.Cartesian3.fromDegrees(DATA.vehicle.lon[k], DATA.vehicle.lat[k], DATA.vehicle.altitude[k]));
});
// The flown track stays drawn after the breakup: a second position that holds at the breakup point.
const trailPosition = new Cesium.SampledPositionProperty();
trailPosition.forwardExtrapolationType = Cesium.ExtrapolationType.HOLD;
DATA.vehicle.t.forEach((dt, k) => {
  if (dt <= tNatural) trailPosition.addSample(atTime(dt), vehiclePosition.getValue(atTime(dt)));
});
trailPosition.addSample(atTime(tNatural), vehiclePosition.getValue(atTime(tNatural)));
const groundTrack = DATA.vehicle.lon.map((lon, k) => Cesium.Cartesian3.fromDegrees(lon, DATA.vehicle.lat[k], 0));

function addScene(viewer) {
  const entities = viewer.entities;
  const vehicle = entities.add({
    name: "vehicle",
    availability: new Cesium.TimeIntervalCollection([new Cesium.TimeInterval({ start, stop: atTime(tNatural) })]),
    position: vehiclePosition,
    point: { pixelSize: 9, color: Cesium.Color.WHITE, outlineColor: Cesium.Color.BLACK, outlineWidth: 2 },
    label: {
      text: new Cesium.CallbackProperty((time) => {
        const position = vehiclePosition.getValue(time);
        if (!position) return "";
        return `${(Cesium.Cartographic.fromCartesian(position).height / 1e3).toFixed(0)} km`;
      }, false),
      font: "13px sans-serif", fillColor: Cesium.Color.WHITE, outlineColor: Cesium.Color.BLACK, outlineWidth: 3,
      style: Cesium.LabelStyle.FILL_AND_OUTLINE, pixelOffset: new Cesium.Cartesian2(0, -18),
    },
  });
  entities.add({
    name: "flown track",
    position: trailPosition,
    path: {
      leadTime: 0, trailTime: 1e5, width: 3, resolution: 5,
      material: new Cesium.PolylineGlowMaterialProperty({ glowPower: 0.2, color: Cesium.Color.WHITE }),
    },
  });
  entities.add({
    name: "nominal ground track",
    polyline: {
      positions: groundTrack, width: 1.5, arcType: Cesium.ArcType.GEODESIC,
      material: new Cesium.PolylineDashMaterialProperty({ color: COLOR_TRACK.withAlpha(0.7), dashLength: 12 }),
    },
  });
  entities.add({
    name: "nominal intact impact",
    position: Cesium.Cartesian3.fromDegrees(META.impact.lon, META.impact.lat, 0),
    point: { pixelSize: 8, color: Cesium.Color.BLACK, outlineColor: Cesium.Color.WHITE, outlineWidth: 2 },
    label: {
      text: "intact impact", font: "12px sans-serif", fillColor: Cesium.Color.WHITE,
      outlineColor: Cesium.Color.BLACK, outlineWidth: 3, style: Cesium.LabelStyle.FILL_AND_OUTLINE,
      pixelOffset: new Cesium.Cartesian2(0, 16),
    },
  });
  const outline = new Cesium.CallbackProperty((time) => ellipseAt(secondsAfterBurn(time)), false);
  entities.add({
    name: "97% debris ellipse",
    polygon: {
      hierarchy: new Cesium.CallbackProperty((time) => new Cesium.PolygonHierarchy(
        ellipseAt(secondsAfterBurn(time))), false),
      material: COLOR_ELLIPSE.withAlpha(0.28), height: 0,
    },
    polyline: { positions: outline, width: 2, material: COLOR_ELLIPSE, arcType: Cesium.ArcType.GEODESIC, loop: true },
  });
  return { vehicle, debris: addDebris(viewer) };
}

// --- debris: one point collection per breakup time, the current one shown ---------------------
function addDebris(viewer) {
  return FRAMES.map((frame) => {
    const points = viewer.scene.primitives.add(new Cesium.PointPrimitiveCollection());
    frame.debris_lon.forEach((lon, k) => points.add({
      position: Cesium.Cartesian3.fromDegrees(lon, frame.debris_lat[k], 200),
      pixelSize: 3.5, color: COLOR_DEBRIS.withAlpha(0.85),
    }));
    points.show = false;
    return points;
  });
}

// --- which breakup time, and the ellipse between two of them ---------------------------------
function frameIndex(dt) {
  let k = 0;
  while (k + 1 < FRAMES.length && FRAMES[k + 1].t <= dt) k += 1;
  return k;
}

function ellipseAt(dt) {
  const k = frameIndex(dt);
  const here = FRAMES[k].outline;
  if (!here) return [];
  const next = k + 1 < FRAMES.length && !FRAMES[k + 1].natural ? FRAMES[k + 1].outline : null;
  const fraction = next ? Cesium.Math.clamp((dt - FRAMES[k].t) / (FRAMES[k + 1].t - FRAMES[k].t), 0, 1) : 0;
  return here.map(([lon, lat], j) => {
    if (!next) return Cesium.Cartesian3.fromDegrees(lon, lat, 0);
    return Cesium.Cartesian3.fromDegrees(lon + fraction * (next[j][0] - lon), lat + fraction * (next[j][1] - lat), 0);
  });
}

const scenes = [addScene(track), addScene(zone)];

// --- cameras -----------------------------------------------------------------------------------
// The camera follows the vehicle, then stays over the breakup point once the vehicle is gone
// (Cesium would otherwise drop the tracking and leave the camera wherever it was).
track.trackedEntity = track.entities.add({
  name: "camera target",
  position: trailPosition,
  point: { pixelSize: 1, color: Cesium.Color.TRANSPARENT }, // Cesium tracks only entities it draws
  viewFrom: new Cesium.Cartesian3(-2.2e6, -2.2e6, 1.6e6), // behind (south-west of) and above the vehicle
});
zone.camera.setView({
  destination: Cesium.Cartesian3.fromDegrees(META.impact.lon - 5.5, META.impact.lat - 11, 1.15e6),
  orientation: { heading: Cesium.Math.toRadians(28), pitch: Cesium.Math.toRadians(-48), roll: 0 },
});

// --- the heads-up line, and which debris set is shown ----------------------------------------------
const hud = document.getElementById("hud");
let shown = -1;
track.clock.onTick.addEventListener((clock) => {
  const dt = secondsAfterBurn(clock.currentTime);
  const k = frameIndex(dt);
  if (k !== shown) {
    scenes.forEach((scene) => scene.debris.forEach((points, j) => { points.show = j === k; }));
    shown = k;
  }
  const frame = FRAMES[k];
  const position = vehiclePosition.getValue(clock.currentTime);
  const altitude = position ? Cesium.Cartographic.fromCartesian(position).height / 1e3 : 0;
  const size = frame.axes_km ? ` · 97% of debris within ${frame.axes_km[0].toLocaleString()} × ` +
    `${frame.axes_km[1].toLocaleString()} km` : "";
  const orbit = frame.landed < 0.995 ? ` · ${Math.round(100 * (1 - frame.landed))}% of pieces stay in orbit` : "";
  const risk = frame.ec > 0
    ? `E<sub>c</sub> (expected casualties) given breakup ${frame.ec.toExponential(1)} ± ${frame.ec_se.toExponential(0)}`
    : `E<sub>c</sub> (expected casualties) given breakup 0 (no populated hits in ${META.n_flights} flights)`;
  const head = dt >= tNatural
    ? `T+${(dt / 60).toFixed(1)} min · <b>broke up</b> (heating, 72–84 km): debris falling`
    : `T+${(dt / 60).toFixed(1)} min after the reentry burn · vehicle at ${altitude.toFixed(0)} km · <b>if it broke up now:</b>`;
  hud.innerHTML = `${head}<br><span class="risk">${risk}${size}${orbit}</span>`;
});

// --- the sunlight toggle ---------------------------------------------------------------------------
const sunlightButton = document.getElementById("sunlight");
sunlightButton.addEventListener("click", () => {
  const on = sunlightButton.getAttribute("aria-pressed") !== "true";
  [track, zone].forEach((viewer) => viewer.setSunlight(on));
  sunlightButton.setAttribute("aria-pressed", String(on));
  sunlightButton.textContent = `Sunlight: ${on ? "on" : "off"}`;
});

document.getElementById("about").innerHTML =
  `${META.dvmag_burn.toFixed(0)} m/s deorbit burn from a ${(META.altitude_orbit / 1e3).toFixed(0)} km orbit, ` +
  `landing at ${META.impact.lat.toFixed(1)}°, ${META.impact.lon.toFixed(1)}° (peak ${META.peak_decel_g0} g). ` +
  `At each instant, ${META.n_flights} dispersed flights are broken up there (a failure; pieces separate at up to ` +
  `50 m/s); orange: where their hazardous pieces land, red: the ellipse holding 97% of them. The footprint runs ` +
  `ahead of the vehicle, because the pieces keep most of its speed. The last stage is the planned breakup from ` +
  `heating. Fragment catalog and failure are illustrative. Press ▶ on the left view; drag the timeline to scrub. ` +
  `Sunlight follows the real time of the flight (${META.epoch_burn_utc.slice(0, 16).replace("T", " ")} UTC burn).`;
