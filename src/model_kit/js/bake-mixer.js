// The kit's light mixer: sums the layers `model-kit bake` wrote, live, in three.js.
//
//   const bake = await loadBake('bake/bake.json', renderer);
//   const gltf = await new GLTFLoader().loadAsync('bake/<layout>.glb');
//   const lit = applyBake(gltf.scene, bake);  // how many baked parts it found under the scene
//   const baked = Object.keys(bake.info.uv_channel).length;
//   if (lit < baked) throw new Error(`${baked - lit} baked parts are not in this .glb`);
//   setLights(bake, { window: { color: [1, 0.9, 0.7], strength: 2 }, lamp: { color: [1, 1, 1], strength: 0 } });
//   scene.add(...liveLights(bake.info.lights, values).made);  // the direct light an `indirect` bake leaves out
//   const glowing = glowParts(gltf.scene, bake.info.lights, values);  // a lamp's shade shows its bulb
//
// Glow. A glow part (a mesh a light lists in its `glow`, such as a lamp's shade) is display-only
// light: it shows the sum, over each layer whose light lists it, of that layer's colour times its
// `glow` (`values[layer].glow`, 0 when left out), times the part's own base colour (light that
// comes through a cloth takes the cloth's colour), as its material's `emissive` (and its base
// picture as `emissiveMap`), and lights nothing. `glowParts` gives each such mesh a material of its own, so a part that shares the
// source material stays dark; `tuneGlow` sets the glow again when the page's look changes. Call
// them before or after `applyBake`: either way the mesh keeps its light map and its shader.
//
// A layer is one switchable group of lights, baked at white and strength 1. `setLights` keys its
// values by LAYER name (a layer a value does not name stays white at strength 1) and redraws
// every light map as the sum, over the layers, of picture x colour x strength x UNITS.
//
// Units. `strength` is BLENDER's strength for the layer's lights, not three.js's intensity: a
// sun's irradiance in W/m^2, a point's or spot's power in W, a hemisphere's world strength. A
// texel holds the irradiance of its layer at strength 1, divided by pi (`bake.json` "units":
// "irradiance/pi"). A page that holds three.js intensities converts each with
// `strengthFromThree(kind, intensity)`, by the factors in STRENGTH_PER_THREE; the kind of each
// light is in `bake.json` (`layers.<layer>.baked_lights.<light>.kind`). Passing a three.js
// intensity as `strength` lights a baked bulb 4 pi (12.6) times too dim and a baked sky pi times
// too bright. For a version 2 stage, `strength` is per real metre, and a point, spot or area
// light is baked at strength 1 times its `scale`, which `bake.json`'s
// `baked_lights.<id>.strength` records. A sun and a hemisphere are baked at strength 1.
//
// `full` mode drops live direct, ambient and hemisphere light on still meshes. It does NOT drop
// image-based light (`scene.environment`): a page that sets a scene environment in `full` mode
// gets it on top of the bake. The mixer never sets one.
//
// Reflections. When `bake.json` lists `reflections` (a `full` bake whose stage has reflection
// points), each point has one 360 degree picture per layer: the radiance Cycles sees from the
// point, each light at strength 1 times its `scale` (`reflection_units`: "radiance"). For each
// point the mixer sums its layers (picture x colour x strength, factor 1: three.js takes radiance
// as it is, so UNITS, which is for irradiance, is not applied), filters the sum with three.js's
// PMREMGenerator, and sets it as `envMap` on each baked mesh whose placement takes that point, so
// metal and glossy finishes reflect the baked scene. On those meshes the shader loses the one line
// that adds the environment's matte light (ENV_DIFFUSE_LINE): the light map already holds all
// of it. A stage with no reflection points gives no mesh an environment and no shader change.
//
// Import map: the page maps the bare specifier `three` to its copy of three.js; compare.html
// shows how. Pictures are held top row first, as the .glb's v runs (v = 0 is the top row). A
// reflection picture's top row looks up (+y), its middle column along +x, and a column further
// right turns toward +z: three.js's own equirectangular layout, once its rows are uploaded
// bottom row first.

import * as THREE from 'three';
import { EXRLoader } from './vendor/loaders/EXRLoader.js';

// The factor that turns a baked texel into three.js `lightMap` irradiance. Measured in
// test/blender/test_bake_units.py: a white plane under a Blender sun of strength 1 bakes to texel
// 0.318359 (half float), a DirectionalLight of intensity 1 lights the same plane to 0.318310, and
// 3.1411 as UNITS makes the light map match it. That is pi to 0.02%: three.js multiplies a
// lightMap texel by the Lambert 1/pi itself, and the baked texel already holds that 1/pi.
export const UNITS = Math.PI;

// The one line of three.js's `RE_IndirectSpecular_Physical` (ShaderChunk
// `lights_physical_pars_fragment`, the vendored r170) that adds an environment's irradiance as
// matte light. A baked mesh's light map already holds all its matte light, so on a mesh with a
// reflection the mixer removes this line and nothing else: sheen, clear coat and both specular
// terms stay. A three.js without it throws in `applyBake`, so a newer copy is looked at, not
// silently lit twice.
export const ENV_DIFFUSE_LINE = 'reflectedLight.indirectDiffuse += diffuse * cosineWeightedIrradiance;';

// The Blender strength of one unit of three.js intensity, per light kind (linear, no tone map):
// a layer of Blender strength S lights a surface as a three.js light of intensity S divided by
// this. Sun: a DirectionalLight of intensity S, measured (test/blender/test_bake_units.py).
// Point: Blender's S watts are S / (4 pi) candela, the physical watt-to-candela factor of a light
// that sends its power evenly all round; `--compare` matched a live slab under it to 1%. Spot:
// Blender's spot keeps the point's intensity inside its cone, so the same factor; derived, not
// measured. Hemisphere: the world half of strength S is a HemisphereLight of pi x S (a uniform
// sky of radiance S gives irradiance pi x S); derived, not measured. An area light has no factor:
// three.js's RectAreaLight takes luminance, and nothing here measures the match.
export const STRENGTH_PER_THREE = Object.freeze({
  sun: 1,
  point: 4 * Math.PI,
  spot: 4 * Math.PI,
  hemisphere: 1 / Math.PI,
});

/** The Blender `strength` that lights a layer as a three.js light of `kind` at `intensity`. It
 * does not include the scale factor: in a scene at a scale other than 1, a live three.js point or
 * spot light of intensity I matches a layer strength of `strengthFromThree(kind, I)` divided by
 * that light's `scale`. */
export function strengthFromThree(kind, intensity) {
  const factor = STRENGTH_PER_THREE[kind];
  if (factor === undefined) {
    throw new Error(`bake-mixer: no three.js factor for a light of kind "${kind}" (kinds: ${Object.keys(STRENGTH_PER_THREE).join(', ')})`);
  }
  return intensity * factor;
}

/**
 * The live three.js lights of a bake's stage: one per light in `lights` (`bake.json`'s `lights`,
 * the stage's lights as placed: a piece light at its placement, a work area as its spot), lit at
 * the three.js intensity of its layer's value in `values` (`{layer: {color, strength}}`, as
 * `setLights` takes; a layer it does not name is white at strength 1). In `indirect` mode a page
 * adds these to its scene for the direct light the bake leaves out, and lights its live pieces
 * with them in either mode. A light whose record says `live: false` (it is on one of the stage's
 * `full_layers`, so the bake holds its direct light) gets no live light and is listed in `baked`.
 *
 * Each stand-in is lit by this file's own factors (STRENGTH_PER_THREE: sun measured, point
 * matched to 1%, spot and hemisphere derived). A point or spot stand-in is also times its light's
 * `scale`, as in the bake: three.js measures falloff in scene units, as Cycles does. An area
 * light has no live stand-in and is listed in `skipped`. A light is named by its id
 * (`light.name`) and carries its layer (`light.userData.layer`), so a page can find it to give
 * it a shadow, and `tuneLights` retunes it. Returns `{made, skipped, baked}`: `made` holds the lights and the
 * targets of the directional and spot ones, to add to a scene.
 */
export function liveLights(lights, values = {}) {
  const made = [];
  const skipped = [];
  const baked = [];
  for (const light of lights) {
    if (light.live === false) {
      baked.push(light.id);
      continue;
    }
    const at = new THREE.Vector3(...light.position);
    const aim = light.direction ? new THREE.Vector3(...light.direction) : null;
    const black = new THREE.Color(0, 0, 0);  // `tuneLights` below sets every colour and intensity
    let one = null;
    if (light.kind === 'sun') {
      one = new THREE.DirectionalLight(black, 0);
    } else if (light.kind === 'point') {
      one = new THREE.PointLight(black, 0, 0, 2);
    } else if (light.kind === 'spot') {
      one = new THREE.SpotLight(black, 0, 0, THREE.MathUtils.degToRad(light.cone_deg), light.blend, 2);
    } else if (light.kind === 'hemisphere') {
      one = new THREE.HemisphereLight(black, black, 0);
    } else {
      skipped.push(light.id);
    }
    if (!one) continue;
    one.name = light.id;
    one.userData.layer = light.layer;
    if (light.kind !== 'hemisphere') one.position.copy(at);
    if (one.target) {
      one.target.position.copy(at).add(aim);
      made.push(one.target);
    }
    made.push(one);
  }
  tuneLights(made, lights, values);
  return { made, skipped, baked };
}

/**
 * Set the colour and intensity of the live lights `liveLights` made (`made`, its targets
 * skipped) from `values`, as `liveLights` itself does: a page that changes its look (day to
 * night) calls this with the new values beside `setLights`. `lights` is the same list
 * `liveLights` took; a made light it does not name is an error.
 */
export function tuneLights(made, lights, values = {}) {
  const byId = new Map(lights.map((light) => [light.id, light]));
  for (const one of made) {
    if (!one.isLight) continue;
    const light = byId.get(one.name);
    if (!light) {
      throw new Error(`bake-mixer: live light "${one.name}" is no light of this list (lights: ${[...byId.keys()].join(', ')})`);
    }
    const { color = [1, 1, 1], strength = 1 } = values[light.layer] || {};
    const scale = light.kind === 'point' || light.kind === 'spot' ? light.scale : 1;
    one.intensity = (strength / STRENGTH_PER_THREE[light.kind]) * scale;
    const half = light.kind === 'hemisphere' && light.sky_ground === 'ground' ? one.groundColor : one.color;
    half.setRGB(color[0], color[1], color[2], THREE.LinearSRGBColorSpace);
  }
}

/** Each glow part's name in `lights` (`bake.json`'s `lights`) to the set of layers whose lights
 * list it. */
function glowLayers(lights) {
  const layers = new Map();
  for (const light of lights) {
    for (const name of light.glow || []) {
      if (!layers.has(name)) layers.set(name, new Set());
      layers.get(name).add(light.layer);
    }
  }
  return layers;
}

/**
 * Give every mesh under `root` that a light of `lights` (`bake.json`'s `lights`) lists in its
 * `glow` a material of its own, and set its glow from `values` (`{layer: {color, strength,
 * glow}}`, as `setLights` takes, plus `glow`), as `tuneGlow` does. The material's base picture
 * (`map`), if it has one, becomes its `emissiveMap` too, so the glow takes the part's own colour
 * where its picture does. Every such mesh gets its own
 * material whatever its sum, so a page that opens in a look with no glow lights it when its look
 * changes. A mesh is found by its bake name (`bakeName`), so every mesh of a glTF group of that
 * name is one. The copy keeps the source's `onBeforeCompile` and `customProgramCacheKey`, which
 * `Material.clone` drops, so a mesh `applyBake` already took keeps its shader. Returns the meshes,
 * for `tuneGlow`. Throws for a glow name that is no mesh under `root`, and for a glow mesh whose
 * material has no `emissive`.
 */
export function glowParts(root, lights, values = {}) {
  const known = new Set(glowLayers(lights).keys());
  const made = [];
  const found = new Set();
  root.traverse((object) => {
    if (!object.isMesh) return;
    const name = bakeName(object, known);
    if (name === null) return;
    const own = (m) => {
      if (!m.emissive) {
        throw new Error(`bake-mixer: glow part "${name}" has a ${m.type}, which has no emissive colour to glow with`);
      }
      const copy = m.clone();
      copy.onBeforeCompile = m.onBeforeCompile;
      copy.customProgramCacheKey = m.customProgramCacheKey;
      copy.emissiveMap = m.map || null;
      copy.needsUpdate = true;
      return copy;
    };
    object.material = Array.isArray(object.material) ? object.material.map(own) : own(object.material);
    object.userData.glow = name;
    found.add(name);
    made.push(object);
  });
  const missing = [...known].filter((name) => !found.has(name));
  if (missing.length) {
    throw new Error(`bake-mixer: glow part ${missing.map((n) => `"${n}"`).join(', ')} is no mesh under this root`);
  }
  tuneGlow(made, lights, values);
  return made;
}

/**
 * Set the glow of the meshes `glowParts` returned (`made`) from `values`, as `glowParts` itself
 * does: each mesh's material takes, as `emissive` at intensity 1, the sum over the layers whose
 * lights list it of that layer's colour times its `glow` (0 when left out), times the material's
 * own base colour (`color`; its base picture is the `emissiveMap`), black included, so a look
 * with no glow turns it dark again. A page that changes its look calls this beside
 * `setLights` and `tuneLights`. `lights` is the same list `glowParts` took; a mesh it lists in no
 * light's `glow` is an error.
 */
export function tuneGlow(made, lights, values = {}) {
  const layers = glowLayers(lights);
  for (const mesh of made) {
    const name = mesh.userData.glow;
    if (!layers.has(name)) {
      throw new Error(`bake-mixer: glow mesh "${name}" is in no light's glow (glow parts: ${[...layers.keys()].join(', ')})`);
    }
    const total = [0, 0, 0];
    for (const layer of layers.get(name)) {
      const { color = [1, 1, 1], glow = 0 } = values[layer] || {};
      for (let c = 0; c < 3; c++) total[c] += color[c] * glow;
    }
    for (const m of Array.isArray(mesh.material) ? mesh.material : [mesh.material]) {
      const base = m.color ? [m.color.r, m.color.g, m.color.b] : [1, 1, 1];
      m.emissive.setRGB(total[0] * base[0], total[1] * base[1], total[2] * base[2],
                        THREE.LinearSRGBColorSpace);
      m.emissiveIntensity = 1;
    }
  }
}

const VERTEX = `
varying vec2 vUv;
void main() {
  vUv = position.xy * 0.5 + 0.5;
  gl_Position = vec4(position.xy, 0.0, 1.0);
}`;

/** The layer picture as a nearest-filtered float texture, row 0 = the picture's top row. */
function pictureTexture(picture) {
  const { width, height, data } = picture;
  const texture = new THREE.DataTexture(data, width, height, THREE.RGBAFormat, THREE.FloatType);
  texture.flipY = false;
  texture.minFilter = texture.magFilter = THREE.NearestFilter;
  texture.generateMipmaps = false;
  texture.needsUpdate = true;
  return texture;
}

/** The sum pass: one fragment shader that adds every layer picture scaled by its own uniform. */
function sumPass(names, textures) {
  const uniforms = {};
  let body = 'vec3 sum = vec3(0.0);\n';
  names.forEach((name, i) => {
    uniforms[`t${i}`] = { value: textures[name] };
    uniforms[`k${i}`] = { value: new THREE.Vector3() };
    body += `sum += texture2D(t${i}, vUv).rgb * k${i};\n`;
  });
  const decl = names.map((_, i) => `uniform sampler2D t${i}; uniform vec3 k${i};`).join('\n');
  const material = new THREE.ShaderMaterial({
    uniforms,
    vertexShader: VERTEX,
    fragmentShader: `${decl}\nvarying vec2 vUv;\nvoid main() {\n${body}gl_FragColor = vec4(sum, 1.0);\n}`,
    depthTest: false,
    depthWrite: false,
    toneMapped: false,
  });
  const scene = new THREE.Scene();
  scene.add(new THREE.Mesh(new THREE.PlaneGeometry(2, 2), material));
  return { scene, camera: new THREE.Camera(), material };
}

/** A reflection picture (top row first) as a nearest-filtered float texture uploaded bottom row
 * first: three.js's equirectangular lookup takes v = 0 as straight down. The light pictures above
 * keep their top row at v = 0, so this is the one flip, not a second. */
function equirectTexture(picture) {
  const { width, height, data } = picture;
  const rows = new Float32Array(data.length);
  const row = width * 4;
  for (let y = 0; y < height; y++) {
    rows.set(data.subarray((height - 1 - y) * row, (height - y) * row), y * row);
  }
  return pictureTexture({ width, height, data: rows });
}

/** A light map target (`height` defaults to `width`): float where the GPU can draw and filter
 * it, else half float. */
function makeTarget(renderer, width, height = width) {
  const ext = (name) => renderer.extensions.has(name);
  const full = ext('EXT_color_buffer_float') && ext('OES_texture_float_linear');
  if (!full && !ext('EXT_color_buffer_half_float') && !ext('EXT_color_buffer_float')) {
    throw new Error('bake-mixer: this GPU cannot draw to a float or half-float texture, so the light map would stay black');
  }
  const target = new THREE.WebGLRenderTarget(width, height, {
    type: full ? THREE.FloatType : THREE.HalfFloatType,
    format: THREE.RGBAFormat,
    minFilter: THREE.LinearFilter,
    magFilter: THREE.LinearFilter,
    generateMipmaps: false,
    depthBuffer: false,
  });
  target.texture.flipY = false;
  return target;
}

const MODES = ['full', 'indirect'];  // every `mode` a bake record can have

/** Throw unless `info` (`bake.json`'s content) is a record this mixer reads: version 1, a `mode`
 * it knows, layer pictures in "irradiance/pi", reflection pictures in "radiance". The kit's Python reader
 * (`core/bake_record.py`) refuses the same records. */
function checkRecord(info) {
  if (info.bake !== 1) {
    throw new Error(`bake-mixer: bake (the record's version) is ${JSON.stringify(info.bake)}; only 1 is read`);
  }
  if (info.units !== 'irradiance/pi') {
    throw new Error(`bake-mixer: units is ${JSON.stringify(info.units)}; only "irradiance/pi" is read`);
  }
  if (!MODES.includes(info.mode)) {
    throw new Error(`bake-mixer: mode is ${JSON.stringify(info.mode)}; only ${MODES.map((m) => `"${m}"`).join(' and ')} are read`);
  }
  if ((info.reflections || info.reflection_units != null) && info.reflection_units !== 'radiance') {
    throw new Error(`bake-mixer: the bake gives reflections in the unit ${JSON.stringify(info.reflection_units)}; only "radiance" is read (reflection_units)`);
  }
}

/**
 * A Bake from `bake.json`'s content and the layer pictures `{layer: {width, height, data}}`
 * (data: RGBA float32, top row first). `reflections` holds each reflection point's pictures the
 * same way, `{point: {layer: picture}}`, one per layer for each point `bake.json` lists.
 * `loadBake` calls this; a test can call it with pictures it made.
 *
 * The Bake's `reflections` maps each point to its layer textures (`textures`), its sum
 * (`sum`, an equirectangular render target) and its filtered environment (`env`, the
 * PMREMGenerator's render target, whose texture is the meshes' `envMap`).
 *
 * Throws for a bake with more layers than the graphics card reads pictures in one shader
 * (`renderer.capabilities.maxTextures`: WebGL 2 promises 16), and for a layer picture that is not
 * `size` x `size`.
 */
export function makeBake(info, pictures, renderer, reflections = {}) {
  checkRecord(info);
  const names = Object.keys(info.layers);
  const { maxTextures } = renderer.capabilities;
  if (names.length > maxTextures) {
    throw new Error(`bake-mixer: this bake has ${names.length} layers, and this graphics card reads ${maxTextures} pictures at once: the light map would stay black. Bake fewer layers`);
  }
  for (const name of names) {
    const { width, height } = pictures[name];
    if (width !== info.size || height !== info.size) {
      throw new Error(`bake-mixer: the picture of layer "${name}" is ${width}x${height}, not ${info.size}x${info.size}`);
    }
  }
  const textures = Object.fromEntries(names.map((n) => [n, pictureTexture(pictures[n])]));
  const filters = new Map(); // picture width -> PMREMGenerator; one generator keeps one size
  const points = {};
  for (const [point, entry] of Object.entries(info.reflections || {})) {
    const given = reflections[point] || {};
    const own = {};
    for (const name of names) {
      const picture = given[name];
      if (!picture) {
        throw new Error(`bake-mixer: no reflection picture for point "${point}", layer "${name}"`);
      }
      if (picture.width !== entry.size || picture.height !== entry.size / 2) {
        throw new Error(`bake-mixer: the reflection picture of point "${point}", layer "${name}" is ${picture.width}x${picture.height}, not ${entry.size}x${entry.size / 2}`);
      }
      own[name] = equirectTexture(picture);
    }
    const sum = makeTarget(renderer, entry.size, entry.size / 2);
    sum.texture.mapping = THREE.EquirectangularReflectionMapping;
    if (!filters.has(entry.size)) filters.set(entry.size, new THREE.PMREMGenerator(renderer));
    points[point] = {
      textures: own, pass: sumPass(names, own), sum, env: null,
      filter: filters.get(entry.size), placements: entry.placements,
    };
  }
  const bake = {
    info, renderer, names, textures, size: info.size,
    pass: sumPass(names, textures),
    targets: new Map(), // UV channel -> render target; one per channel in use
    values: {},
    reflections: points,
  };
  mixReflections(bake); // so each point's `env` exists before `applyBake` hands it out
  return bake;
}

/** The response to a fetch of `url`. Throws, naming the file and the status, when the server does
 * not send it: its error page would be read as a picture. */
async function fetched(url) {
  const response = await fetch(url);
  if (!response.ok) {
    throw new Error(`bake-mixer: cannot fetch ${url.href}: ${response.status} ${response.statusText}`.trim());
  }
  return response;
}

/** Fetch `bake.json` at `url`, every layer picture and every reflection picture beside it. */
export async function loadBake(url, renderer) {
  const base = new URL(url, document.baseURI);
  const info = await (await fetched(base)).json();
  checkRecord(info);
  const files = {};
  for (const [name, layer] of Object.entries(info.layers)) {
    files[name] = await (await fetched(new URL(layer.picture, base))).arrayBuffer();
  }
  for (const file of reflectionFiles(info)) {
    files[file] = await (await fetched(new URL(file, base))).arrayBuffer();
  }
  return bakeFromFiles(info, files, renderer);
}

/** Every reflection picture file `bake.json` names, as written there. */
function reflectionFiles(info) {
  return Object.values(info.reflections || {}).flatMap((entry) => Object.values(entry.pictures));
}

/** Each reflection picture's bytes, `{point: {layer: bytes}}`, taken from `files` under the name
 * `named(file)` gives the file `bake.json` records. A file `files` lacks throws, naming it. */
function reflectionBytes(info, files, named) {
  const out = {};
  for (const [point, entry] of Object.entries(info.reflections || {})) {
    out[point] = {};
    for (const [layer, file] of Object.entries(entry.pictures)) {
      const name = named(file);
      if (!files[name]) {
        throw new Error(`bake-mixer: no reflection picture file "${name}" (point "${point}", layer "${layer}")`);
      }
      out[point][layer] = files[name];
    }
  }
  return out;
}

/** An .exr the bake wrote, read to RGBA float32, top row first (the loader gives the bottom row
 * first). */
function readExr(exr, bytes) {
  const { width, height, data } = exr.parse(bytes);
  const flipped = new Float32Array(data.length);
  const row = width * 4;
  for (let y = 0; y < height; y++) {
    flipped.set(data.subarray((height - 1 - y) * row, (height - y) * row), y * row);
  }
  return { width, height, data: flipped };
}

/**
 * A Bake from `bake.json`'s content and each picture file as bytes: a layer's picture under the
 * layer's name (`{layer: ArrayBuffer}`, the .exr as the bake wrote it), and each reflection
 * picture under its file name as `bake.json` records it (`reflect-<point>-<layer>.exr`). For a
 * page that holds the files itself, such as one self-contained HTML file with the bake inlined;
 * `loadBake` fetches the files and calls this. A file it lacks throws, naming it.
 */
export function bakeFromFiles(info, files, renderer) {
  checkRecord(info);
  const exr = new EXRLoader().setDataType(THREE.FloatType);
  const pictures = {};
  for (const name of Object.keys(info.layers)) {
    if (!files[name]) throw new Error(`bake-mixer: no picture file for the layer "${name}"`);
    pictures[name] = readExr(exr, files[name]);
  }
  const reflections = {};
  for (const [point, byLayer] of Object.entries(reflectionBytes(info, files, (file) => file))) {
    reflections[point] = {};
    for (const [layer, bytes] of Object.entries(byLayer)) {
      reflections[point][layer] = readExr(exr, bytes);
    }
  }
  return makeBake(info, pictures, renderer, reflections);
}

/** Unpack a PNG `model-kit bake` wrote beside a layer's `.exr` (`core/hdr_png.py`): 8-bit RGBA,
 * every row's filter 0, colour times 2^(alpha - 136). The bytes are read here, not through an
 * <img> or a canvas, which would multiply colour by alpha. Returns the picture as RGBA float32,
 * top row first. Any other kind of PNG throws. */
export async function decodeHdrPng(buffer) {
  const bytes = new Uint8Array(buffer);
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const magic = [137, 80, 78, 71, 13, 10, 26, 10];
  if (bytes.length < 8 || magic.some((b, i) => bytes[i] !== b)) throw new Error('bake-mixer: not a PNG');
  let width = 0, height = 0, head = '';
  const parts = [];
  for (let at = 8; at + 8 <= bytes.length;) {
    const length = view.getUint32(at);
    const kind = String.fromCharCode(...bytes.subarray(at + 4, at + 8));
    if (kind === 'IHDR') {
      width = view.getUint32(at + 8); height = view.getUint32(at + 12);
      head = [...bytes.subarray(at + 16, at + 21)].join(',');
    } else if (kind === 'IDAT') parts.push(bytes.subarray(at + 8, at + 8 + length));
    at += 12 + length;
  }
  if (head !== '8,6,0,0,0') throw new Error('bake-mixer: the PNG is not 8-bit RGBA without interlace');
  const stream = new Blob(parts).stream().pipeThrough(new DecompressionStream('deflate'));
  const raw = new Uint8Array(await new Response(stream).arrayBuffer());
  const row = 1 + width * 4;
  if (raw.length !== height * row) throw new Error(`bake-mixer: the PNG holds ${raw.length} bytes, not ${height * row}`);
  const data = new Float32Array(width * height * 4);
  for (let y = 0; y < height; y++) {
    if (raw[y * row] !== 0) throw new Error('bake-mixer: a PNG row is filtered; only filter 0 is read');
    for (let x = 0; x < width; x++) {
      const i = y * row + 1 + x * 4, o = (y * width + x) * 4, e = raw[i + 3];
      const scale = e ? 2 ** (e - 136) : 0;
      data[o] = raw[i] * scale; data[o + 1] = raw[i + 1] * scale; data[o + 2] = raw[i + 2] * scale;
      data[o + 3] = 1;
    }
  }
  return { width, height, data };
}

/** `bakeFromFiles` for the PNG pictures (`<layer>.png`, see `decodeHdrPng`): `files` maps each
 * layer's name to its PNG's ArrayBuffer, and each reflection picture's PNG name (the name
 * `bake.json` records, with `.png` for `.exr`, as `model-kit bake-web` writes it) to its
 * ArrayBuffer. For a page on a host that serves no `.exr`. A file it lacks throws, naming it. */
export async function bakeFromPngFiles(info, files, renderer) {
  checkRecord(info);
  const names = Object.keys(info.layers);
  for (const name of names) {
    if (!files[name]) throw new Error(`bake-mixer: no picture file for the layer "${name}"`);
  }
  const bytes = reflectionBytes(info, files, (file) => file.replace(/\.exr$/, '.png'));
  const decoded = await Promise.all(names.map((name) => decodeHdrPng(files[name])));
  const reflections = {};
  for (const [point, byLayer] of Object.entries(bytes)) {
    reflections[point] = {};
    for (const [layer, png] of Object.entries(byLayer)) {
      reflections[point][layer] = await decodeHdrPng(png);
    }
  }
  return makeBake(info, Object.fromEntries(names.map((name, i) => [name, decoded[i]])), renderer,
    reflections);
}

export async function loadBakeScene(url, bake) {
  const { GLTFLoader } = await import('./vendor/loaders/GLTFLoader.js');
  const glb = new URL(`${bake.info.layout}.glb`, new URL(url, document.baseURI));
  return (await new GLTFLoader().loadAsync(glb.href)).scene;
}

/** The bake's name for a mesh: its own name or an ancestor's (a glTF mesh of several parts is a
 * group), read from `userData.name` first, as GLTFLoader strips `/` from `name`. */
export function bakeName(object, known) {
  for (let o = object; o; o = o.parent) {
    for (const name of [o.userData && o.userData.name, o.name]) {
      if (name && known.has(name)) return name;
    }
  }
  return null;
}

// In `full` mode a still mesh takes no live light: after the light loop, direct light and the
// ambient and hemisphere irradiance are cleared, so only the light map (added next) is left. A
// clear coat and a sheen gather their direct light in sums of their own, so those are cleared too.
// `physical` is null, or the text of `lights_physical_pars_fragment` less ENV_DIFFUSE_LINE
// (`dropEnvDiffuse`) for a mesh with a reflection; its program takes its own cache key.
function dropLiveLight(material, physical = null) {
  material.onBeforeCompile = (shader) => {
    shader.fragmentShader = shader.fragmentShader.replace(
      '#include <lights_fragment_begin>',
      `#include <lights_fragment_begin>
      reflectedLight.directDiffuse = vec3(0.0);
      reflectedLight.directSpecular = vec3(0.0);
      #ifdef USE_CLEARCOAT
      clearcoatSpecularDirect = vec3(0.0);
      #endif
      #ifdef USE_SHEEN
      sheenSpecularDirect = vec3(0.0);
      #endif
      #if defined( RE_IndirectDiffuse )
      irradiance = vec3(0.0);
      #endif`);
    if (physical !== null) {
      shader.fragmentShader = shader.fragmentShader.replace(
        '#include <lights_physical_pars_fragment>', physical);
    }
  };
  const key = physical === null ? 'bake-still' : 'bake-still-env';
  material.customProgramCacheKey = () => key;
}

/** Three.js's `lights_physical_pars_fragment` less ENV_DIFFUSE_LINE. Throws, quoting the line,
 * when the chunk no longer holds it. */
export function dropEnvDiffuse() {
  const chunk = THREE.ShaderChunk.lights_physical_pars_fragment;
  if (!chunk.includes(ENV_DIFFUSE_LINE)) {
    throw new Error(`bake-mixer: three.js's lights_physical_pars_fragment no longer holds the line "${ENV_DIFFUSE_LINE}", which the mixer removes so a reflection does not light a baked mesh's matte surface a second time; look at this three.js before using reflections with it`);
  }
  return chunk.replace(ENV_DIFFUSE_LINE, '');
}

/**
 * Give every still mesh under `root` a light map on the UV channel `bake.json` records, and in
 * `full` mode switch live light off on it. A part the bake lists under `unseen`, and any mesh
 * it does not name (a live piece), is left alone.
 *
 * When the bake has reflection points, each baked mesh whose placement takes a point (the
 * point's `placements` in `bake.json`; a part `<placement>/<part>` belongs to `<placement>`) and
 * whose material is three.js's physical one (MeshStandardMaterial or MeshPhysicalMaterial, as a
 * glTF loads) gets that point's filtered environment as `envMap`, at `envMapIntensity` 1, and
 * loses ENV_DIFFUSE_LINE from its shader. Throws when three.js no longer holds that line, for
 * reflections in a bake that is not `full` (an `indirect` stage takes none), and, in a bake with
 * reflections, for a baked part whose name has no "/" (its placement is unknown).
 *
 * Returns how many of the bake's parts (`uv_channel`'s names) got a light map. Fewer than all
 * means some baked part was not found under `root` by name, so it draws with no bake.
 */
export function applyBake(root, bake) {
  const { uv_channel: channels, mode } = bake.info;
  const pointOf = new Map(); // placement id -> its point's filtered environment
  let physical = null;
  if (Object.keys(bake.reflections).length) {
    if (mode !== 'full') {
      throw new Error(`bake-mixer: this bake lists reflections but its mode is "${mode}"; reflections need a full bake`);
    }
    physical = dropEnvDiffuse();
    for (const point of Object.values(bake.reflections)) {
      for (const placement of point.placements) pointOf.set(placement, point);
    }
  }
  const known = new Set(Object.keys(channels));
  for (const name of bake.info.unseen || []) known.add(name);
  const applied = new Set();
  root.traverse((object) => {
    if (!object.isMesh) return;
    const name = bakeName(object, known);
    if (name === null || !(name in channels)) return;
    applied.add(name);
    const channel = channels[name];
    if (!bake.targets.has(channel)) {
      const target = makeTarget(bake.renderer, bake.size);
      target.texture.channel = channel;
      bake.targets.set(channel, target);
    }
    const target = bake.targets.get(channel);
    // The bake names every baked part `<placement>/<part>`. A part without the "/" cannot say its
    // placement, so with reflections it stops here rather than draw without, or with another
    // placement's, reflection.
    const slash = name.lastIndexOf('/');
    if (slash < 0 && physical !== null) {
      throw new Error(`bake-mixer: baked part "${name}" is not named <placement>/<part>, so its reflection point is unknown`);
    }
    const point = (slash < 0 ? null : pointOf.get(name.slice(0, slash))) || null;
    const clone = (m) => {
      const own = m.clone();
      own.lightMap = target.texture;
      own.lightMapIntensity = 1;
      const shines = point !== null && own.isMeshStandardMaterial === true;
      if (shines) {
        own.envMap = point.env.texture;
        own.envMapIntensity = 1;
      }
      if (mode === 'full') dropLiveLight(own, shines ? physical : null);
      own.needsUpdate = true;
      return own;
    };
    object.material = Array.isArray(object.material) ? object.material.map(clone) : clone(object.material);
  });
  setLights(bake, bake.values);
  return applied.size;
}

/** Set a sum pass's per-layer factors from `values`: colour x strength x `factor`. */
function setFactors(bake, pass, values, factor) {
  bake.names.forEach((name, i) => {
    const { color = [1, 1, 1], strength = 1 } = values[name] || {};
    pass.material.uniforms[`k${i}`].value.set(
      color[0] * strength * factor, color[1] * strength * factor, color[2] * strength * factor);
  });
}

/** Sum each reflection point's layers at `bake.values` (factor 1: the pictures hold radiance)
 * and filter the sum again into the point's environment, which keeps its texture. */
function mixReflections(bake) {
  const { renderer } = bake;
  const held = { target: renderer.getRenderTarget(), autoClear: renderer.autoClear };
  renderer.autoClear = true;
  for (const point of Object.values(bake.reflections)) {
    setFactors(bake, point.pass, bake.values, 1);
    renderer.setRenderTarget(point.sum);
    renderer.render(point.pass.scene, point.pass.camera);
    point.env = point.filter.fromEquirectangular(point.sum.texture, point.env);
  }
  renderer.setRenderTarget(held.target);
  renderer.autoClear = held.autoClear;
}

/**
 * Redraw every light map and every reflection. `values` maps a layer name to `{color: [r, g, b]
 * (linear), strength}`; a layer it does not name is drawn white at strength 1; strength 0 draws
 * the layer as zero. A reflection takes its layers' colour and strength as the light map does.
 */
export function setLights(bake, values) {
  for (const key of Object.keys(values)) {
    if (!bake.names.includes(key)) {
      throw new Error(`bake-mixer: "${key}" is no layer of this bake (layers: ${bake.names.join(', ')})`);
    }
  }
  bake.values = values;
  const { renderer, pass } = bake;
  setFactors(bake, pass, values, UNITS);
  const held = { target: renderer.getRenderTarget(), autoClear: renderer.autoClear };
  renderer.autoClear = true;
  for (const target of bake.targets.values()) {
    renderer.setRenderTarget(target);
    renderer.render(pass.scene, pass.camera);
  }
  renderer.setRenderTarget(held.target);
  renderer.autoClear = held.autoClear;
  mixReflections(bake);
}

/** The pixels of the light map on `channel` as RGBA float32, row 0 = the bottom row of the
 * target = the picture's top row. For tests and for looking. */
export function readTarget(bake, channel) {
  const target = bake.targets.get(channel);
  const { size, renderer } = bake;
  if (target.texture.type === THREE.FloatType) {
    const out = new Float32Array(size * size * 4);
    renderer.readRenderTargetPixels(target, 0, 0, size, size, out);
    return out;
  }
  const raw = new Uint16Array(size * size * 4);
  renderer.readRenderTargetPixels(target, 0, 0, size, size, raw);
  return Float32Array.from(raw, (h) => THREE.DataUtils.fromHalfFloat(h));
}
