/*
 * archivist.js - The Archivist (PROTOTYPE, experiments/archivist.html).
 *
 * The page opens on my first painting, The Archivist. Step inside and the painting turns into
 * a 3D hall: the painting is projected onto the walls, floor and ceiling from the exact spot it
 * was painted from, so at first the 3D hall looks exactly like the painting. As the camera
 * walks in, the projection fades and the hall becomes a real space, lit only by your lantern.
 *
 * Scroll (or swipe, or the arrow keys) to walk; scroll back and you turn around. The pointer
 * (or a tap) is the lantern.
 * - Behind where you start, a desk: its computer opens the regular website.
 * - Niches set into the shelves hold collections; each lights up the first time your lantern
 *   finds it, and the counter at the bottom keeps score. Click one to open it.
 * - The "Painting exhibits" doorway leads into a gallery (EXHIBIT). At its end, a small room
 *   branches into more galleries (ROOMS). Click a painting to step up to it.
 * - The "Photography" doorway leads into a hallway with one hallway per set branching off it,
 *   zigzagging left and right (PHOTO_LIGHTS colours each one's string lights).
 * - Another doorway leads into a square room of large paintings (SQUARE), where you can look
 *   around freely: drag to look, click the floor to walk there.
 * - Somewhere near the end of the hall, an unmarked doorway leads to a window into the studio.
 * - Everything you've found appears on the map (the Map button at the bottom).
 *
 * The building is described by the lists near the top: PLACES (what's in the hall), EXHIBIT,
 * ROOMS and SQUARE (the paintings). Paintings come from assets/js/data.js and photographs from
 * assets/js/photos-data.js, so new ones appear by themselves. Sizes, colours and lights are in
 * SETTINGS.
 *
 * Paintings are loaded only when you get near them: a small copy (1024 px) on the wall, the
 * full image when you step up to one. Open the page through a local server (VS Code's Live
 * Server) to see them: browsers block 3D images loaded straight from the folder.
 */
(() => {
  const T = window.THREE;
  const $ = (id) => document.getElementById(id);
  const canvas = $('room');
  const intro = $('intro');
  const introImg = $('intro-img');
  const sheet = $('sheet');
  const sheetBody = $('sheet-body');
  const hint = $('hint');
  const foundNav = $('found');
  const foundCount = $('found-count');
  const toast = $('toast');
  const endNote = $('end');
  const subtitle = $('subtitle');
  const leave = $('leave');
  const card = $('piece');
  const detail = $('detail');
  const fullSite = $('full-site'); // at the computer: the page it shows, on the real site
  const roomsNav = $('rooms');
  const fade = $('fade');
  const mapBox = $('map');
  const mapCanvas = $('map-canvas');
  const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;
  const touch = matchMedia('(hover: none)').matches;
  const fromFolder = location.protocol === 'file:';
  const arriving = new URLSearchParams(location.search).get('at'); // 'studio' = back from the studio

  const P = window.ARCHIVIST_PAINTING;
  introImg.src = P.src;

  // ---- No 3D? Show the painting and a way into the site -------------------------------
  let renderer = null;
  try {
    renderer = new T.WebGLRenderer({ canvas, antialias: true });
  } catch (e) {
    renderer = null;
  }
  if (!T || !renderer) {
    $('no3d').hidden = false;
    $('enter').hidden = true;
    return;
  }
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  renderer.outputColorSpace = T.SRGBColorSpace;

  // ---- Settings --------------------------------------------------------------------------
  // Measured from the painting: your eye is 1.6 m up, 0.85 m from the right shelves and
  // 2.7 m from the left ones. The hall runs from z = +1.5 to z = 1.5 - length.
  const HALL = { left: -2.69, right: 0.85, height: 6.8, length: 70, eye: 1.6 };
  const SETTINGS = {
    lantern: 16, // how bright your lantern is
    lanternUpClose: 2.5, // ...and when you step up to a painting
    galleryLight: 3.5, // the soft light in the galleries
    galleryWall: '#2a1220', // gallery wall colour
    paintingSize: 0.85, // long side of each painting, in metres
    gap: 1.6, // metres between paintings (they alternate sides)
    nearPainting: 14, // load a painting's small copy when you're this close (metres)
    farPainting: 28, // ...and let it go when you're this far
    wallImage: 1024, // size of the small copies on the walls, in pixels
  };
  const MID = (HALL.left + HALL.right) / 2; // the middle of the hall, where you walk
  const NEAR = 1.5;
  const FAR = NEAR - HALL.length;
  const ZC = NEAR - HALL.length / 2;
  // The painting's perspective, as the tangent of the angle to each edge of the picture
  // (left, right, top, bottom), seen from where it was painted, looking straight down the hall.
  const PAINTING = { l: -1.065, r: 0.285, t: 0.496, b: -0.437 };
  const START_Z = -3; // where you stand after stepping in
  const BACK_Z = -0.5; // how far back you can walk, toward the desk
  const END_Z = FAR + 24; // how far down the hall you can walk

  // The square room of large paintings: one series, oldest first
  const SQUARE_SERIES = 'inner-world';
  const sqSeries = (window.SERIES || []).find((s) => s.id === SQUARE_SERIES) || {};
  const SQUARE = {
    title: sqSeries.title || 'Inner World',
    line: sqSeries.note || '',
    show: (p) => (p.series || []).includes(SQUARE_SERIES),
    size: 10, // metres from wall to wall
    height: 4.6,
    paintingSize: 1.8, // long side of each painting, in metres
  };

  // The colour of each photo set's string lights (others get the first one)
  const PHOTO_LIGHTS = {
    default: '#ffd9a0',
    'Lights out': '#ff5a4a',
    Urban: '#ffd9a0',
    Interiors: '#ffe9c4',
    Skate: '#9fd3ff',
    People: '#ffb3d1',
    'Music and shows': '#c8b6ff',
    'Close-up': '#b8ffcf',
    'Double exposure': '#ff9ec4',
  };
  // Photographs: long side and spacing (metres), and the height of the wire they hang from
  const PHOTO = { size: 0.6, gap: 0.8, first: 3.4, wire: 2.15 };

  // What's in the hall. `door` leads into a corridor (built below); the rest are niches in
  // the shelves. `side` is the wall, `z` how far down the hall (negative = further).
  // `secret` places aren't on the counter. `sign` is written over a doorway.
  const PLACES = [
    {
      key: 'exhibits',
      name: 'Painting exhibits',
      side: 'left',
      z: -9,
      door: 'exhibit',
      sign: 'Painting exhibits',
    },
    {
      key: 'photography',
      name: 'Photography',
      side: 'right',
      z: -12,
      door: 'photos',
      sign: 'Photography',
    },
    { key: 'journal', name: 'Journal', side: 'left', z: -19 },
    { key: 'library', name: 'Library', side: 'right', z: -24 },
    { key: 'engineering', name: 'Engineering', side: 'left', z: -29 },
    { key: 'music', name: 'Music', side: 'right', z: -34 },
    { key: 'square', name: SQUARE.title, side: 'left', z: -36, door: 'square', sign: SQUARE.title },
    { key: 'studio', name: 'The studio', side: 'right', z: -40, door: 'studio', secret: true },
  ];
  const NICHE = { w: 1.4, h: 0.85, y: 1.45, depth: 0.5 }; // size of a niche, in metres
  const DOOR = { w: 1.8, h: 2.7 };

  // The first gallery, behind the "Painting exhibits" doorway: one series, in order
  const EXHIBIT_SERIES = 'moments-worth-the-distance';
  const series = (window.SERIES || []).find((s) => s.id === EXHIBIT_SERIES) || {};
  const EXHIBIT = {
    title: series.title || 'Paintings',
    lines: [
      [series.when, series.where].filter(Boolean).join(' · '),
      series.note || '',
      series.route || '',
    ],
    show: (p) => (p.series || []).includes(EXHIBIT_SERIES),
    order: 'oldest', // in the order of the trip
  };
  // The galleries that branch off the room at the end of the first one. `door` is where
  // its doorway is: 'ahead-left', 'ahead-right', 'left' or 'right'.
  const ROOMS = [
    {
      title: 'People',
      door: 'ahead-left',
      line: 'Portraits from life: friends, strangers, and the people who give a place its character.',
      show: (p) => p.subjects.includes('People'),
    },
    {
      title: 'Places',
      door: 'ahead-right',
      line: 'Cafés, bars, streets and rooms, painted on the spot.',
      show: (p) => p.subjects.includes('Places'),
    },
    {
      title: 'Landscape',
      door: 'left',
      line: 'Mountains, coasts, parks and lakes, painted outside.',
      show: (p) => p.subjects.includes('Landscape'),
    },
    {
      title: 'Expressive',
      door: 'right',
      line: 'Colour and gesture first: thoughts, music and feelings given a shape.',
      show: (p) => p.subjects.includes('Expressive'),
    },
  ];

  // ---- Panels for the niches (the same kind as the studio's) ---------------------------
  const esc = (s) =>
    String(s).replace(
      /[&<>"]/g,
      (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c],
    );
  const thumbs = (items, cls = '') =>
    `<div class="thumbs ${cls}">${items
      .map(
        (i) => `<a href="${i.href}"><img src="${i.src}" alt="${esc(i.alt)}" loading="lazy" /></a>`,
      )
      .join('')}</div>`;
  const panel = (kicker, title, text, body, href, button) =>
    `<div class="kicker">${kicker}</div><h2>${title}</h2><p>${text}</p>${body}<a class="btn" href="${href}">${button}</a>`;
  const latest = (list) =>
    [...(list || [])].sort((a, b) => (b.date || '').localeCompare(a.date || ''));
  const PANELS = {
    journal: () =>
      panel(
        'A stack of sketchbooks',
        'Journal',
        'Sketches, studies and notes from the studio, the train and everywhere in between.',
        thumbs(
          latest(window.JOURNAL)
            .slice(0, 6)
            .map((e) => ({
              href: window.entryUrl ? window.entryUrl(e) : 'journal.html',
              src: `assets/img/journal/${e.images[0]}`,
              alt: e.title,
            })),
        ),
        'journal.html',
        'Open the journal →',
      ),
    library: () =>
      panel(
        'The books I keep',
        'Library',
        'The books on my desk right now, and the ones that shaped how I see things.',
        thumbs(
          (window.BOOKS || [])
            .filter((b) => b.shelf === 'In progress')
            .slice(0, 6)
            .map((b) => ({
              href: 'library.html',
              src: `assets/img/library/c-${b.img}.jpg`,
              alt: b.title,
            })),
          'books',
        ),
        'library.html',
        'Browse the library →',
      ),
    engineering: () =>
      panel(
        'A little robot arm',
        'Engineering',
        'Robotics, medical devices and product development, from my PhD to Kickr Design.',
        thumbs(
          [
            ['e-asimo', 'Daniel with the humanoid robot ASIMO'],
            ['e-autospine', 'MRI-guided spinal injection robot'],
            ['e-crawler', 'Pipe-crawling inspection robot'],
            ['e-swarm', 'Swarm robotics test bed'],
            ['e-prosthesis', 'Low-cost modular hand prosthesis'],
            ['e-vr', 'Surgical planning in virtual reality'],
          ].map(([f, alt]) => ({
            href: 'engineering.html',
            src: `assets/img/engineering/${f}.jpg`,
            alt,
          })),
        ),
        'engineering.html',
        'All the engineering work →',
      ),
    music: () =>
      panel(
        'A record and its sleeve',
        'Music',
        'Put the music on and wander through everything: paintings, photos and the journal, all mixed together.',
        '',
        'wander.html',
        'Feel free to wander →',
      ),
  };

  // ---- Scene and camera ----------------------------------------------------------------
  const scene = new T.Scene();
  scene.background = new T.Color('#0b0604');
  scene.fog = new T.FogExp2('#0b0604', 0.07);
  const camera = new T.PerspectiveCamera(60, 1, 0.05, 120);
  camera.position.set(0, HALL.eye, 0);
  const loader = new T.TextureLoader();

  // Sets a camera's lens from the four edge tangents (lets the view be off-centre like the
  // painting, whose vanishing point is right of the middle)
  const setLens = (cam, l, r, t, b) => {
    const n = cam.near;
    cam.projectionMatrix.makePerspective(l * n, r * n, t * n, b * n, n, cam.far);
    cam.projectionMatrixInverse.copy(cam.projectionMatrix).invert();
  };

  // ---- Textures ------------------------------------------------------------------------
  const canvasTexture = (w, h, draw) => {
    const c = document.createElement('canvas');
    c.width = w;
    c.height = h;
    draw(c.getContext('2d'), w, h);
    const t = new T.CanvasTexture(c);
    t.colorSpace = T.SRGBColorSpace;
    t.anisotropy = 4;
    return t;
  };
  let seed = 7;
  const rnd = () => (seed = (seed * 9301 + 49297) % 233280) / 233280;
  const SPINES = ['#1f7a7a', '#e9c46a', '#d64550', '#2b4c9b', '#3d8b5a', '#e07a5f', '#8e3b6f'];
  // Shelves and floor: pieces of the painting itself, straightened out (archivist-art.js) and
  // repeated, 3.4 m to a tile. Mirrored repeats hide the seams.
  const TILES = window.ARCHIVIST_TILES;
  const tile = (src, rx, ry) => {
    const t = loader.load(src);
    t.colorSpace = T.SRGBColorSpace;
    t.wrapS = t.wrapT = T.MirroredRepeatWrapping;
    t.repeat.set(rx, ry);
    t.anisotropy = 8;
    return t;
  };
  const shelfTex = tile(TILES.shelves, 1 / 3.4, 1 / 3.4); // walls' UVs are in metres
  const floorTex = (length) => tile(TILES.floor, 1, length / 3.4);
  const ceilTex = canvasTexture(256, 256, (c, w, h) => {
    c.fillStyle = '#140c08';
    c.fillRect(0, 0, w, h);
    for (let i = 0; i < 90; i++) {
      c.globalAlpha = 0.12;
      c.fillStyle = rnd() < 0.5 ? '#3a2a1e' : '#000';
      c.beginPath();
      c.arc(rnd() * w, rnd() * h, 8 + rnd() * 30, 0, 7);
      c.fill();
    }
  });
  ceilTex.wrapS = ceilTex.wrapT = T.RepeatWrapping;
  ceilTex.repeat.set(2, 20);
  const soft = (inner) =>
    canvasTexture(64, 64, (c) => {
      const g = c.createRadialGradient(32, 32, 0, 32, 32, 32);
      g.addColorStop(0, inner);
      g.addColorStop(1, 'rgba(255,255,255,0)');
      c.fillStyle = g;
      c.fillRect(0, 0, 64, 64);
    });
  const dot = soft('rgba(255,255,255,1)');
  const wash = soft('rgba(255,214,170,0.45)');
  const pool = soft('rgba(255,200,150,0.35)');
  // the glow at the back of a niche: pink and gold, like the lit shelf in the painting
  const glowTex = canvasTexture(256, 160, (c, w, h) => {
    const g = c.createLinearGradient(0, 0, w, 0);
    g.addColorStop(0, '#f6b73c');
    g.addColorStop(0.45, '#f48fb1');
    g.addColorStop(1, '#e0457b');
    c.fillStyle = g;
    c.fillRect(0, 0, w, h);
    for (let i = 0; i < 120; i++) {
      c.globalAlpha = 0.12;
      c.fillStyle = rnd() < 0.5 ? '#fff' : '#b0306a';
      c.fillRect(rnd() * w, rnd() * h, 3 + rnd() * 18, 2 + rnd() * 5);
    }
  });
  // Text drawn onto a texture, for signs and labels: lines are [text, size, weight, colour]
  const label = (lines, w, h, opts = {}) => {
    const draw = (c) => {
      const pad = opts.pad || 40;
      c.fillStyle = opts.bg || '#f1ece4';
      c.fillRect(0, 0, w, h);
      c.textAlign = opts.center ? 'center' : 'left';
      const x = opts.center ? w / 2 : pad;
      let y = pad;
      for (const [text, size, weight, color] of lines) {
        c.font = `${weight || 400} ${size}px "DM Sans", sans-serif`;
        c.fillStyle = color || '#330428';
        let line = '';
        for (const word of String(text).split(' ')) {
          const test = line ? `${line} ${word}` : word;
          if (c.measureText(test).width > w - 2 * pad && line) {
            c.fillText(line, x, y + size);
            y += size * 1.35;
            line = word;
          } else line = test;
        }
        c.fillText(line, x, y + size);
        y += size * 1.35 + (opts.gap || 10);
      }
    };
    const t = canvasTexture(w, h, draw);
    // draw it again once the site's fonts have loaded
    if (document.fonts)
      document.fonts.ready.then(() => {
        draw(t.image.getContext('2d'));
        t.needsUpdate = true;
      });
    return t;
  };
  const sign = (text) =>
    label([[text, 34, 700, '#3a1404']], 512, 96, {
      bg: '#f2b134',
      pad: 22,
      center: true,
    });

  // ---- Small building helpers ----------------------------------------------------------
  const surfaces = []; // what the lantern can shine on
  const targets = []; // what can be clicked
  const add = (mesh, parent = scene) => {
    parent.add(mesh);
    surfaces.push(mesh);
    return mesh;
  };
  const lit = (map) => new T.MeshStandardMaterial({ map, roughness: 0.9 });
  const flat = (tex, w, h) =>
    new T.Mesh(new T.PlaneGeometry(w, h), new T.MeshBasicMaterial({ map: tex, fog: false }));
  // A wall `len` long and `h` high, centred on 0 along its length, facing +z, with doorways
  // cut from the bottom ({ c: centre, w, h }) and holes ({ c, y: centre height, w, h })
  const wallGeo = (len, h, doors = [], holes = []) => {
    const s = new T.Shape();
    s.moveTo(-len / 2, 0);
    for (const d of [...doors].sort((a, b) => a.c - b.c)) {
      s.lineTo(d.c - d.w / 2, 0);
      s.lineTo(d.c - d.w / 2, d.h);
      s.lineTo(d.c + d.w / 2, d.h);
      s.lineTo(d.c + d.w / 2, 0);
    }
    s.lineTo(len / 2, 0);
    s.lineTo(len / 2, h);
    s.lineTo(-len / 2, h);
    for (const o of holes) {
      const hole = new T.Path();
      hole.moveTo(o.c - o.w / 2, o.y - o.h / 2);
      hole.lineTo(o.c + o.w / 2, o.y - o.h / 2);
      hole.lineTo(o.c + o.w / 2, o.y + o.h / 2);
      hole.lineTo(o.c - o.w / 2, o.y + o.h / 2);
      s.holes.push(hole);
    }
    return new T.ShapeGeometry(s);
  };
  const box = (w, h, d, color, x, y, z, parent) => {
    const m = new T.Mesh(
      new T.BoxGeometry(w, h, d),
      // a faint glow of its own, so the side away from the lantern isn't pitch black
      new T.MeshStandardMaterial({
        color,
        roughness: 0.7,
        emissive: color,
        emissiveIntensity: 0.12,
      }),
    );
    m.position.set(x, y, z);
    parent.add(m);
    return m;
  };
  const glowPlane = (tex, w, h) =>
    new T.Mesh(
      new T.PlaneGeometry(w, h),
      new T.MeshBasicMaterial({
        map: tex,
        transparent: true,
        blending: T.AdditiveBlending,
        depthWrite: false,
      }),
    );
  const glowSprite = (color, size) => {
    const s = new T.Sprite(
      new T.SpriteMaterial({
        map: dot,
        color,
        transparent: true,
        opacity: 0,
        blending: T.AdditiveBlending,
        depthWrite: false,
      }),
    );
    s.scale.setScalar(size);
    return s;
  };
  // the turn (around the vertical) that points a group's forward (−z) along `dir`
  const yawFor = (dir) => Math.atan2(-dir.x, -dir.z);

  // ---- The painting, projected (for the opening) ---------------------------------------
  const paintTex = loader.load(P.src);
  paintTex.colorSpace = T.SRGBColorSpace;
  // the painting's projector: where the painter stood, with the painting's lens
  const projector = new T.PerspectiveCamera(50, 1, 0.05, 200);
  projector.position.set(0, HALL.eye, 0);
  projector.updateMatrixWorld();
  setLens(projector, PAINTING.l, PAINTING.r, PAINTING.t, PAINTING.b);
  const paintMat = new T.ShaderMaterial({
    uniforms: {
      map: { value: paintTex },
      opacity: { value: 1 },
      projMatrix: {
        value: new T.Matrix4().multiplyMatrices(
          projector.projectionMatrix,
          projector.matrixWorldInverse,
        ),
      },
    },
    vertexShader: `
      uniform mat4 projMatrix;
      varying vec4 vP;
      void main() {
        vec4 world = modelMatrix * vec4(position, 1.0);
        vP = projMatrix * world;
        gl_Position = projectionMatrix * viewMatrix * world;
      }`,
    fragmentShader: `
      uniform sampler2D map;
      uniform float opacity;
      varying vec4 vP;
      void main() {
        if (vP.w <= 0.0) discard;
        vec2 uv = vP.xy / vP.w * 0.5 + 0.5;
        if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0) discard;
        gl_FragColor = vec4(texture2D(map, uv).rgb, opacity);
        #include <colorspace_fragment>
      }`,
    transparent: true,
    depthWrite: false,
    depthTest: false,
  });
  // The painting goes on plain copies of the hall's surfaces, drawn over everything else
  const W = HALL.right - HALL.left;
  const painted = (geo, setup) => {
    const m = new T.Mesh(geo, paintMat);
    setup(m);
    m.renderOrder = 10;
    scene.add(m);
    return m;
  };
  const paintedHall = [
    painted(new T.PlaneGeometry(HALL.length, HALL.height), (m) => {
      m.rotation.y = Math.PI / 2;
      m.position.set(HALL.left, HALL.height / 2, ZC);
    }),
    painted(new T.PlaneGeometry(HALL.length, HALL.height), (m) => {
      m.rotation.y = -Math.PI / 2;
      m.position.set(HALL.right, HALL.height / 2, ZC);
    }),
    painted(new T.PlaneGeometry(W, HALL.length), (m) => {
      m.rotation.x = -Math.PI / 2;
      m.position.set(MID, 0, ZC);
    }),
    painted(new T.PlaneGeometry(W, HALL.length), (m) => {
      m.rotation.x = Math.PI / 2;
      m.position.set(MID, HALL.height, ZC);
    }),
    painted(new T.PlaneGeometry(W, HALL.height), (m) => m.position.set(MID, HALL.height / 2, FAR)),
  ];

  // ---- The hall ------------------------------------------------------------------------
  // The two shelf walls, with doorways and niches cut into them. Along the left wall,
  // distance runs the other way to the right one.
  for (const side of ['left', 'right']) {
    const left = side === 'left';
    const c = (z) => (left ? ZC - z : z - ZC);
    const here = PLACES.filter((p) => p.side === side);
    const geo = wallGeo(
      HALL.length,
      HALL.height,
      here.filter((p) => p.door).map((p) => ({ c: c(p.z), w: DOOR.w, h: DOOR.h })),
      here.filter((p) => !p.door).map((p) => ({ c: c(p.z), y: NICHE.y, w: NICHE.w, h: NICHE.h })),
    );
    const wall = new T.Mesh(geo, lit(shelfTex));
    wall.rotation.y = left ? Math.PI / 2 : -Math.PI / 2;
    wall.position.set(left ? HALL.left : HALL.right, 0, ZC);
    add(wall);
  }
  {
    const floor = new T.Mesh(new T.PlaneGeometry(W, HALL.length), lit(floorTex(HALL.length)));
    floor.rotation.x = -Math.PI / 2;
    floor.position.set(MID, 0, ZC);
    add(floor);
    const ceil = new T.Mesh(new T.PlaneGeometry(W, HALL.length), lit(ceilTex));
    ceil.rotation.x = Math.PI / 2;
    ceil.position.set(MID, HALL.height, ZC);
    add(ceil);
    const end = new T.Mesh(
      new T.PlaneGeometry(W, HALL.height),
      new T.MeshBasicMaterial({ color: '#0b0604' }),
    );
    end.position.set(MID, HALL.height / 2, FAR);
    add(end);
    // the shelves behind where you start (you never see them in the painting)
    add(
      new T.Mesh(wallGeo(W, HALL.height).rotateY(Math.PI).translate(MID, 0, NEAR), lit(shelfTex)),
    );
  }

  // ---- Behind where you start: a desk, and a computer that opens the website -----------
  // Built facing +z, then turned around to face down the hall.
  const desk = new T.Group();
  desk.position.set(MID, 0, NEAR - 0.45);
  desk.rotation.y = Math.PI;
  scene.add(desk);
  let deskScreen = null; // the middle of the screen
  let deskMesh = null; // the screen itself
  const monitor = new T.Group();
  let monitorWant = 0; // turned upright (π/2) or not
  {
    const g = desk;
    add(box(1.5, 0.05, 0.7, '#6b3a1f', 0, 0.76, 0, g), g);
    for (const x of [-0.7, 0.7])
      for (const z of [-0.3, 0.3]) box(0.05, 0.74, 0.05, '#3a1f10', x, 0.37, z, g);
    // the computer
    box(0.25, 0.02, 0.18, '#222', 0, 0.795, -0.15, g);
    box(0.06, 0.32, 0.06, '#222', 0, 0.95, -0.17, g);
    // the monitor turns upright (like a pivot monitor) on a phone, to show the site tall
    monitor.position.set(0, 1.22, -0.17);
    g.add(monitor);
    box(0.88, 0.56, 0.04, '#151515', 0, 0, 0, monitor);
    // the keyboard: on a phone, tap it at the computer to go to the full site
    const keys = box(0.45, 0.02, 0.15, '#d8d2c8', 0, 0.795, 0.12, g);
    keys.userData.keyboard = true;
    targets.push(keys);
    const screen = new T.Mesh(
      new T.PlaneGeometry(0.82, 0.512),
      new T.MeshBasicMaterial({ color: '#ffffff', fog: false }),
    );
    screen.position.set(0, 0, 0.022);
    monitor.add(screen);
    deskMesh = screen;
    // the home page on the screen (a picture of it; words only, opened straight from the folder)
    if (fromFolder) {
      screen.material.map = label(
        [
          ['Daniel Enrique Martinez', 64, 700, '#330428'],
          ['Artist · Engineer', 34, 400, '#d7261e'],
        ],
        1024,
        640,
        { center: true, pad: 220 },
      );
    } else {
      loader.load('experiments/assets/img/desk-screen.jpg', (t) => {
        t.colorSpace = T.SRGBColorSpace;
        screen.material.map = t;
        screen.material.needsUpdate = true;
      });
    }
    screen.userData.desk = true;
    targets.push(screen);
    const shine = glowSprite('#cfe0ff', 1.8);
    shine.material.opacity = 0.18;
    shine.position.set(0, 1.22, 0.25);
    g.add(shine);
    // a few things on the desk: a lamp, some books, a mug and a plant
    box(0.12, 0.02, 0.12, '#222', -0.58, 0.795, -0.12, g);
    box(0.02, 0.36, 0.02, '#222', -0.58, 0.98, -0.12, g);
    box(0.16, 0.08, 0.12, '#f2b134', -0.52, 1.17, -0.08, g).rotation.z = -0.4;
    const lamp = glowSprite('#ffc27a', 1.1);
    lamp.material.opacity = 0.5;
    lamp.position.set(-0.5, 1.05, 0);
    g.add(lamp);
    for (let i = 0; i < 4; i++)
      box(0.26, 0.04, 0.19, SPINES[i + 1], 0.56, 0.805 + i * 0.042, -0.1, g).rotation.y = i * 0.12;
    box(0.07, 0.09, 0.07, '#f1ece4', 0.42, 0.83, 0.16, g); // mug
    box(0.12, 0.12, 0.12, '#b85c38', 0.62, 0.84, 0.18, g); // pot
    const leaves = new T.Mesh(
      new T.IcosahedronGeometry(0.12, 0),
      new T.MeshStandardMaterial({
        color: '#3d8b5a',
        emissive: '#3d8b5a',
        emissiveIntensity: 0.15,
      }),
    );
    leaves.position.set(0.62, 1.0, 0.18);
    g.add(leaves);
    g.updateMatrixWorld(true);
    deskScreen = new T.Vector3(0, 1.22, -0.148).applyMatrix4(g.matrixWorld);
  }

  // ---- Niches and doorways in the hall -------------------------------------------------
  const WOOD = '#5a2e14';
  // A framed picture from room-art.js, leaning against the back of a niche
  const framed = (a, hgt, x, parent, tilt = 0) => {
    if (!a) return;
    const g = new T.Group();
    const w = (hgt * a.w) / a.h;
    box(w + 0.04, hgt + 0.04, 0.02, '#2a160b', 0, 0, 0, g);
    const t = loader.load(a.src);
    t.colorSpace = T.SRGBColorSpace;
    const pic = new T.Mesh(new T.PlaneGeometry(w, hgt), new T.MeshBasicMaterial({ map: t }));
    pic.position.z = 0.011;
    g.add(pic);
    g.position.set(x, -NICHE.h / 2 + hgt / 2 + 0.03, 0.08);
    g.rotation.set(-0.1, tilt, 0);
    parent.add(g);
  };
  const RA = window.ROOM_ART || {};
  const RP = window.ROOM_PINS || {};
  // What sits in each niche (x along the wall, y up from the middle, z out from the back)
  const CONTENTS = {
    journal: (g) => {
      const covers = ['#c7b8ff', '#ffd1e8', '#bfe3ff', '#fff1b8', '#2a160b'];
      for (let i = 0; i < 5; i++) {
        const y = -NICHE.h / 2 + 0.02 + i * 0.037;
        box(0.36, 0.035, 0.26, covers[i], -0.3, y, 0.2, g).rotation.y = (i - 2) * 0.08;
      }
      framed(RP['ig116-1.jpg'], 0.32, 0.12, g, -0.1);
      framed(RP['ig129-1.jpg'], 0.28, 0.42, g, -0.25);
    },
    library: (g) => {
      for (let i = 0; i < 20; i++) {
        const hgt = 0.36 + ((i * 7) % 5) * 0.03;
        const x = -0.55 + i * 0.056;
        box(0.05, hgt, 0.26, SPINES[i % SPINES.length], x, -NICHE.h / 2 + hgt / 2, 0.15, g);
      }
    },
    engineering: (g) => {
      const base = new T.Mesh(
        new T.CylinderGeometry(0.09, 0.11, 0.06, 20),
        new T.MeshStandardMaterial({ color: '#1d1a20' }),
      );
      base.position.set(-0.1, -NICHE.h / 2 + 0.03, 0.2);
      g.add(base);
      box(0.06, 0.32, 0.06, '#f2b705', -0.05, -0.2, 0.2, g).rotation.z = 0.35;
      box(0.05, 0.26, 0.05, '#f2b705', 0.1, 0.0, 0.2, g).rotation.z = -0.9;
      box(0.04, 0.08, 0.06, '#c9c9d2', 0.22, 0.06, 0.2, g);
      const gear = new T.Mesh(
        new T.TorusGeometry(0.1, 0.03, 8, 12),
        new T.MeshStandardMaterial({ color: '#c9c9d2', metalness: 0.6, roughness: 0.4 }),
      );
      gear.position.set(0.42, -0.25, 0.15);
      g.add(gear);
    },
    music: (g) => {
      framed(RA['ransack-reality'], 0.5, -0.15, g, 0.08);
      const rec = new T.Mesh(
        new T.CylinderGeometry(0.22, 0.22, 0.01, 40),
        new T.MeshStandardMaterial({ color: '#111', roughness: 0.3 }),
      );
      rec.rotation.x = Math.PI / 2;
      rec.position.set(0.26, -0.18, 0.06);
      g.add(rec);
      const middle = new T.Mesh(
        new T.CircleGeometry(0.06, 24),
        new T.MeshBasicMaterial({ color: '#d7261e' }),
      );
      middle.position.set(0.26, -0.18, 0.066);
      g.add(middle);
    },
  };

  const places = [];
  for (const p of PLACES) {
    const left = p.side === 'left';
    const out = new T.Vector3(left ? 1 : -1, 0, 0); // from the wall into the hall
    const g = new T.Group(); // its own directions: x along the wall, z out into the hall
    g.position.set(left ? HALL.left : HALL.right, p.door ? 0 : NICHE.y, p.z);
    g.rotation.y = left ? Math.PI / 2 : -Math.PI / 2;
    scene.add(g);
    const w = p.door ? DOOR.w : NICHE.w;
    const h = p.door ? DOOR.h : NICHE.h;
    let back = null;
    if (!p.door) {
      // a box seen from inside, set into the wall: wooden sides and a glowing back
      const woodIn = new T.MeshStandardMaterial({ color: WOOD, roughness: 0.8, side: T.BackSide });
      back = new T.MeshBasicMaterial({ map: glowTex, color: '#2a1a1a', side: T.BackSide });
      const inside = new T.Mesh(new T.BoxGeometry(w, h, NICHE.depth), [
        woodIn,
        woodIn,
        woodIn,
        woodIn,
        woodIn,
        back,
      ]);
      inside.position.z = -NICHE.depth / 2;
      add(inside, g);
      const stuff = new T.Group();
      stuff.position.z = -NICHE.depth + 0.02;
      g.add(stuff);
      CONTENTS[p.key](stuff);
    }
    // a wooden frame around the opening
    const fy = p.door ? h / 2 : 0;
    box(w + 0.16, 0.08, 0.06, WOOD, 0, fy + h / 2 + 0.04, 0.02, g);
    if (!p.door) box(w + 0.16, 0.08, 0.06, WOOD, 0, -h / 2 - 0.04, 0.02, g);
    box(0.08, h, 0.06, WOOD, -w / 2 - 0.04, fy, 0.02, g);
    box(0.08, h, 0.06, WOOD, w / 2 + 0.04, fy, 0.02, g);
    if (p.sign) {
      const s = flat(sign(p.sign), 1.5, 0.28);
      s.position.set(0, h + 0.4, 0.04);
      g.add(s);
    }
    // the glow that comes on once it's found (not for secret places)
    const glow = glowSprite('#ff9ec4', w * 1.8);
    glow.position.set(0, fy, 0.3);
    if (!p.secret) g.add(glow);
    // an invisible box over the opening, for clicking
    const hit = new T.Mesh(
      new T.BoxGeometry(w, h, 0.6),
      new T.MeshBasicMaterial({ visible: false }),
    );
    hit.position.set(0, fy, 0);
    hit.userData.place = p.key;
    g.add(hit);
    targets.push(hit);
    g.updateMatrixWorld(true);
    const center = new T.Vector3(0, p.door ? 1.4 : 0, 0).applyMatrix4(g.matrixWorld);
    places.push({ ...p, w, h, group: g, back, glow, center, out, found: false, light: 0 });
  }

  // ---- The library chest, and the library room ------------------------------------------
  // A chest sits under the Library niche. Opening the Library lifts its lid, and you drop into
  // a square room of books piled everywhere. The books you haven't looked at yet are stacked on
  // the left; one at a time they fly to the middle, where the box underneath tells you about
  // it (with my note), then on to the stacks on the right as you go on. Scroll, swipe or use
  // the arrows. Covers are assets/img/library/c-<img>.jpg (see library-data.js).
  const libPlace = places.find((p) => p.key === 'library');
  const shelf = (window.BOOKS || []).filter((b) => !b.hide);
  const chest = new T.Group(); // the niche's directions: x along the wall, z out into the hall
  chest.position.copy(libPlace.group.position).setY(0);
  chest.rotation.y = libPlace.group.rotation.y;
  scene.add(chest);
  const lid = new T.Group(); // hinged at the back
  const chestGlow = glowSprite('#ffc27a', 1.4);
  let lidWant = 0; // 1 to open the lid
  {
    const g = chest;
    const body = box(0.8, 0.44, 0.5, '#5a2e16', 0, 0.22, 0.3, g);
    add(body, g);
    body.userData.place = 'library'; // clicking the chest opens the Library too
    targets.push(body);
    for (const x of [-0.3, 0.3]) box(0.04, 0.45, 0.51, '#b08a3e', x, 0.22, 0.3, g); // brass bands
    box(0.74, 0.02, 0.44, '#1a0c06', 0, 0.445, 0.3, g); // the dark inside
    lid.position.set(0, 0.44, 0.05);
    g.add(lid);
    box(0.84, 0.07, 0.52, '#6b3a1f', 0, 0.035, 0.25, lid);
    for (const x of [-0.3, 0.3]) box(0.045, 0.075, 0.53, '#b08a3e', x, 0.035, 0.25, lid);
    box(0.08, 0.08, 0.02, '#d9b45a', 0, -0.03, 0.52, lid); // the clasp
    chestGlow.position.set(0, 0.6, 0.3);
    chestGlow.material.opacity = 0;
    g.add(chestGlow);
    g.updateMatrixWorld(true);
  }
  // the chest seen up close, lid open, just before you drop in
  const chestPose = () => {
    const at = (x, y, z) => new T.Vector3(x, y, z).applyMatrix4(chest.matrixWorld);
    return { pos: at(0, 1.9, 1.6), look: at(0, 0.4, 0.3) };
  };

  // The room: far off to the side of everything else (you only ever get there by the chest).
  // Its own directions: you stand near z = 0 facing −z.
  const LIB = { size: 9, height: 5.2, cap: 20 }; // cap: books in one stack
  const libRoom = new T.Group();
  libRoom.position.set(40, 0, -24);
  libRoom.visible = false;
  scene.add(libRoom);
  {
    const S = LIB.size;
    const H = LIB.height;
    const z0 = 2; // the wall behind you
    add(
      new T.Mesh(
        new T.PlaneGeometry(S, S).rotateX(-Math.PI / 2).translate(0, 0, z0 - S / 2),
        lit(floorTex(S)),
      ),
      libRoom,
    );
    add(
      new T.Mesh(
        new T.PlaneGeometry(S, S).rotateX(Math.PI / 2).translate(0, H, z0 - S / 2),
        new T.MeshStandardMaterial({ color: '#160c10', roughness: 1 }),
      ),
      libRoom,
    );
    // shelves on all four walls
    for (const [x, z, turn] of [
      [0, z0 - S, 0],
      [S / 2, z0 - S / 2, -Math.PI / 2],
      [0, z0, Math.PI],
      [-S / 2, z0 - S / 2, Math.PI / 2],
    ]) {
      const wg = new T.Group();
      wg.position.set(x, 0, z);
      wg.rotation.y = turn;
      libRoom.add(wg);
      add(new T.Mesh(wallGeo(S, H), lit(shelfTex)), wg);
    }
    // two tall arched windows on the far wall, glowing
    for (const x of [-1.9, 1.9]) {
      const w = 1.5;
      const shape = new T.Shape();
      shape.moveTo(-w / 2, 0);
      shape.lineTo(w / 2, 0);
      shape.lineTo(w / 2, 2.2);
      shape.absarc(0, 2.2, w / 2, 0, Math.PI, false);
      shape.lineTo(-w / 2, 0);
      const win = new T.Mesh(
        new T.ShapeGeometry(shape, 24),
        new T.MeshBasicMaterial({ color: '#ffd9a8', fog: false }),
      );
      win.position.set(x, 1.6, z0 - S + 0.02);
      libRoom.add(win);
      const frame = new T.Mesh(
        new T.ShapeGeometry(shape, 24),
        new T.MeshBasicMaterial({ color: '#3a1f10', fog: false }),
      );
      frame.scale.setScalar(1.08);
      frame.position.set(x, 1.5, z0 - S + 0.015);
      libRoom.add(frame);
      box(0.05, 2.9, 0.02, '#3a1f10', x, 3.0, z0 - S + 0.03, libRoom); // the glazing bars
      box(w, 0.05, 0.02, '#3a1f10', x, 3.0, z0 - S + 0.03, libRoom);
      const shine = glowSprite('#ffd2a0', 3.4);
      shine.material.opacity = 0.45;
      shine.position.set(x, 3, z0 - S + 0.4);
      libRoom.add(shine);
    }
    // a lamp-warm light over the middle (this room's own)
    const lamp = new T.PointLight('#ffcf9e', 30, 14, 1.6);
    lamp.position.set(0, 3.6, -2.2);
    libRoom.add(lamp);
    // books piled everywhere (just for looks; the ones you browse are below)
    let seed = 7;
    const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
    for (const [x, z] of [
      [-3.6, -5.8],
      [-2.6, -6.1],
      [3.5, -6.0],
      [2.7, -5.6],
      [-3.7, -2.5],
      [3.8, -2.2],
      [-3.5, -0.3],
      [3.6, 0.4],
      [-0.9, -6.2],
      [0.9, -6.0],
      [-2.9, -4.2],
      [3.1, -4.1],
    ]) {
      let y = 0;
      const n = 4 + Math.floor(rnd() * 12);
      for (let i = 0; i < n; i++) {
        const d = 0.03 + rnd() * 0.04;
        const b = box(
          0.3 + rnd() * 0.12,
          d,
          0.4 + rnd() * 0.12,
          SPINES[i % SPINES.length],
          x,
          y + d / 2,
          z,
          libRoom,
        );
        b.rotation.y = (rnd() - 0.5) * 0.5;
        y += d;
      }
    }
  }
  libRoom.updateMatrixWorld(true);

  // The books you browse: each a box, its cover on the front
  const lib = { at: 0, swipe: 0, wide: 1.45 }; // at: the book in the middle
  const pages = new T.MeshStandardMaterial({ color: '#efe4cf', roughness: 0.9 });
  const libBooks = shelf.map((b, i) => {
    const bw = 0.3;
    const bh = Math.min(0.44, (bw * (b.h || 800)) / 600);
    const depth = 0.03 + (i % 4) * 0.008;
    const cover = new T.MeshBasicMaterial({ color: SPINES[i % SPINES.length], fog: false }); // its colour until the cover loads
    const spine = new T.MeshStandardMaterial({ color: SPINES[i % SPINES.length], roughness: 0.7 });
    const m = new T.Mesh(new T.BoxGeometry(bw, bh, depth), [
      pages,
      spine,
      pages,
      pages,
      cover,
      spine,
    ]);
    m.userData = { book: i, cover, depth, tw: null };
    libRoom.add(m);
    return m;
  });
  const coverOn = (m, on) => {
    const mat = m.userData.cover;
    if (on && !mat.map && !m.userData.loading) {
      const b = shelf[m.userData.book];
      if (fromFolder) {
        mat.map = label([[b.title, 34, 700]], 300, 440, { center: true, pad: 30 });
        mat.color.set('#ffffff');
        mat.needsUpdate = true;
        return;
      }
      m.userData.loading = true;
      loader.load(`assets/img/library/c-${b.img}.jpg`, (t) => {
        m.userData.loading = false;
        t.colorSpace = T.SRGBColorSpace;
        mat.map = t;
        mat.color.set('#ffffff');
        mat.needsUpdate = true;
      });
    } else if (!on && mat.map) {
      mat.map.dispose(); // covers far from the middle are let go, to save memory
      mat.map = null;
      mat.color.set(SPINES[m.userData.book % SPINES.length]);
      mat.needsUpdate = true;
    }
  };
  // Where every book should be for the book in the middle (lib.at): the ones still to come in
  // stacks on the left (the nearest stack on top), the ones you've seen in stacks on the right
  const LIB_MID = new T.Vector3(0, 1.72, -2.4);
  const lying = new T.Quaternion().setFromEuler(new T.Euler(-Math.PI / 2, 0, 0));
  const upright = new T.Quaternion();
  const libLayout = (instant) => {
    const n = shelf.length;
    const stacks = Math.ceil(n / LIB.cap);
    const heights = {};
    const want = libBooks.map(() => null);
    // the left, bottom to top: the last book first
    for (let j = 0, k = n - 1; k > lib.at; j++, k--) {
      const s = stacks - 1 - Math.floor(j / LIB.cap);
      want[k] = ['L', s];
    }
    for (let k = 0; k < lib.at; k++) want[k] = ['R', Math.floor(k / LIB.cap)];
    const order = [...want.keys()].sort((a, b) => (want[a] && want[a][0] === 'L' ? b - a : a - b));
    for (const k of order) {
      const m = libBooks[k];
      const ud = m.userData;
      let pos;
      let rot;
      let scale = 1;
      if (k === lib.at) {
        pos = LIB_MID.clone();
        rot = upright;
        scale = innerWidth <= 760 ? 2.3 : 2.9; // the book in the middle, large
      } else {
        const [side, s] = want[k];
        const key = side + s;
        const y = heights[key] || 0;
        heights[key] = y + ud.depth;
        const x = (side === 'L' ? -1 : 1) * (lib.wide + s * 0.5);
        pos = new T.Vector3(x, y + ud.depth / 2, -3.3 - s * 0.15);
        rot = lying
          .clone()
          .multiply(new T.Quaternion().setFromEuler(new T.Euler(0, 0, Math.sin(k * 2.3) * 0.25)));
      }
      coverOn(m, Math.abs(k - lib.at) <= 2);
      if (instant) {
        m.position.copy(pos);
        m.quaternion.copy(rot);
        m.scale.setScalar(scale);
        ud.tw = null;
      } else if (!ud.tw || !ud.tw.p1.equals(pos)) {
        // fly there: in an arc if it's going far (between a stack and the middle)
        const far = m.position.distanceTo(pos) > 0.5;
        ud.tw = {
          p0: m.position.clone(),
          q0: m.quaternion.clone(),
          s0: m.scale.x,
          p1: pos,
          q1: rot,
          s1: scale,
          t: 0,
          arc: far ? 0.6 : 0,
        };
      }
    }
  };
  // where you stand in the room (further back on a phone, with the stacks closer in)
  const libPose = () => {
    const phone = innerWidth <= 760;
    const at = (x, y, z) => new T.Vector3(x, y, z).applyMatrix4(libRoom.matrixWorld);
    return phone
      ? { pos: at(0, 1.8, 1.0), look: at(0, 1.15, -2.4) }
      : { pos: at(0, 1.85, 0.2), look: at(0, 1.3, -2.4) };
  };
  const libStep = (n) => {
    const next = Math.max(0, Math.min(shelf.length - 1, lib.at + n));
    if (next === lib.at) return;
    lib.at = next;
    libLayout();
    showBookDetail();
  };

  // ---- The journal ------------------------------------------------------------------------
  // Opening the Journal takes a book off its shelf; it comes to you and opens. The pages hold
  // the pictures from the Journal page's entries (window.JOURNAL_TYPES: sketchbooks and
  // notebooks, not Chronicles), newest first: an upright picture on each page, a wide one
  // across both. Click a picture (or "Read more") for the entry's words. Scroll, swipe or the
  // arrows turn the pages.
  const jPlace = places.find((p) => p.key === 'journal');
  const journalTypes = window.JOURNAL_TYPES || ['Sketchbook', 'Notebooks and ideas'];
  const entries = [...(window.JOURNAL || [])]
    .filter((e) => journalTypes.includes(e.type) && e.images && e.images.length)
    .sort((a, b) => (a.date < b.date ? 1 : -1));
  const items = entries.flatMap((e) => e.images.map((src) => ({ e, src }))); // every picture
  const JB = { w: 0.46, h: 0.6, r: 0.035 }; // one page, in metres (r: its rounded corners)
  const jg = new T.Group(); // the niche's directions: x along the wall, z out into the hall
  jg.position.copy(jPlace.group.position).setY(0);
  jg.rotation.y = jPlace.group.rotation.y;
  scene.add(jg);
  const jbook = new T.Group(); // the spine is at x = 0; open, the pages face +z
  jg.add(jbook);
  const leftHalf = new T.Group(); // folds over the right half to close
  jbook.add(leftHalf);
  // a flat board with rounded corners, w × h, d thick
  const board = (w, h, d, color, x, z, parent) => {
    const r = JB.r;
    const sh = new T.Shape();
    sh.moveTo(-w / 2 + r, -h / 2);
    sh.lineTo(w / 2 - r, -h / 2);
    sh.quadraticCurveTo(w / 2, -h / 2, w / 2, -h / 2 + r);
    sh.lineTo(w / 2, h / 2 - r);
    sh.quadraticCurveTo(w / 2, h / 2, w / 2 - r, h / 2);
    sh.lineTo(-w / 2 + r, h / 2);
    sh.quadraticCurveTo(-w / 2, h / 2, -w / 2, h / 2 - r);
    sh.lineTo(-w / 2, -h / 2 + r);
    sh.quadraticCurveTo(-w / 2, -h / 2, -w / 2 + r, -h / 2);
    const m = new T.Mesh(
      new T.ExtrudeGeometry(sh, { depth: d, bevelEnabled: false, curveSegments: 6 }).translate(
        0,
        0,
        -d / 2,
      ),
      new T.MeshStandardMaterial({ color, roughness: 0.8 }),
    );
    m.position.set(x, 0, z);
    parent.add(m);
    return m;
  };
  const pageMat = () =>
    new T.MeshBasicMaterial({ color: '#ffffff', fog: false, transparent: true, alphaTest: 0.5 });
  const pagePlane = (x, parent, back) => {
    const m = new T.Mesh(new T.PlaneGeometry(JB.w - 0.01, JB.h - 0.01), pageMat());
    m.position.set(x, 0, back ? -0.001 : 0.001);
    if (back) m.rotation.y = Math.PI;
    parent.add(m);
    return m;
  };
  const coverCol = '#7a2234';
  board(JB.w + 0.03, JB.h + 0.04, 0.012, coverCol, JB.w / 2, -0.034, jbook); // right cover
  board(JB.w, JB.h, 0.026, '#f3ead8', JB.w / 2, -0.014, jbook); // right pages
  board(JB.w + 0.03, JB.h + 0.04, 0.012, coverCol, -JB.w / 2, -0.034, leftHalf); // left cover
  board(JB.w, JB.h, 0.026, '#f3ead8', -JB.w / 2, -0.014, leftHalf); // left pages
  box(0.03, JB.h + 0.03, 0.05, '#5a1626', 0, 0, -0.03, jbook); // the spine
  const rightPage = pagePlane(JB.w / 2, jbook);
  const leftPage = pagePlane(-JB.w / 2, leftHalf);
  rightPage.userData.jpage = 'R'; // clicking a picture opens its entry
  leftPage.userData.jpage = 'L';
  for (const m of [rightPage, leftPage]) targets.push(m);
  // the page being turned: its front is the right page now, its back the next left page
  const flipper = new T.Group();
  flipper.position.z = 0.002; // just above the pages
  jbook.add(flipper);
  const flipFront = pagePlane(JB.w / 2, flipper);
  const flipBack = pagePlane(JB.w / 2, flipper, true);
  flipper.visible = false;
  // closed, it sits on the shelf: clicking it opens the Journal too (behind the pages, so
  // once it's open the pictures get the clicks)
  const jhit = new T.Mesh(
    new T.BoxGeometry(JB.w * 2, JB.h, 0.02),
    new T.MeshBasicMaterial({ visible: false }),
  );
  jhit.position.z = -0.05;
  jhit.userData.place = 'journal';
  jbook.add(jhit);
  targets.push(jhit);
  const journal = { t: 0, want: 0, spread: 0, flip: null, swipe: 0 };

  // The pictures, loaded as they're needed (their shape decides how they're laid out)
  const pics = new Map();
  const loadPic = (i) => {
    if (!pics.has(i))
      pics.set(
        i,
        new Promise((done) => {
          const img = new Image();
          img.onload = () => done(img);
          img.onerror = () => done(null);
          img.src = `assets/img/journal/${items[i].src}`;
        }),
      );
    return pics.get(i);
  };
  const isWide = (img) => img && img.width > img.height * 1.15;
  // The spreads, worked out as you go: each is one wide picture, or two upright ones side by
  // side (an upright one with no partner nearby gets the left page to itself)
  const spreads = [];
  const used = new Set();
  const buildSpread = async (n) => {
    while (spreads.length <= n) {
      let a = 0;
      while (used.has(a)) a++;
      if (a >= items.length) return false;
      used.add(a);
      const imgA = await loadPic(a);
      if (isWide(imgA)) {
        spreads.push({ wide: true, at: [a] });
        continue;
      }
      // the next upright picture, within the next few
      let b = -1;
      for (let k = a + 1, seen = 0; k < items.length && seen < 4; k++) {
        if (used.has(k)) continue;
        seen++;
        if (!isWide(await loadPic(k))) {
          b = k;
          break;
        }
      }
      if (b >= 0) used.add(b);
      spreads.push({ wide: false, at: b >= 0 ? [a, b] : [a] });
    }
    return true;
  };
  // A spread drawn on paper, as two page pictures (left, right), each picture in a white
  // border with a soft shadow. Kept for spreads near the one you're on.
  const PAGE = { w: 768, h: 1004, pad: 46, round: 58 };
  const spreadTex = new Map();
  const texFor = (n) => {
    if (!spreads[n]) return null;
    if (spreadTex.has(n)) return spreadTex.get(n);
    const sp = spreads[n];
    const W = PAGE.w;
    const H = PAGE.h;
    const make = (left) => {
      const c = document.createElement('canvas');
      c.width = W;
      c.height = H;
      const t = new T.CanvasTexture(c);
      t.colorSpace = T.SRGBColorSpace;
      t.anisotropy = 4;
      return { c, x: c.getContext('2d'), t, left };
    };
    const pages = [make(true), make(false)];
    const draw = async () => {
      const imgs = await Promise.all(sp.at.map(loadPic));
      for (const pg of pages) {
        const { x, left } = pg;
        x.clearRect(0, 0, W, H);
        x.fillStyle = '#f6efe2';
        x.beginPath();
        // rounded on the outside corners only
        const R = PAGE.round;
        x.roundRect(0, 0, W, H, left ? [R, 0, 0, R] : [0, R, R, 0]);
        x.fill();
        x.save();
        x.translate(left ? 0 : -W, 0); // the spread is 2W wide; this page is one half of it
        const P = PAGE.pad;
        const frame = (img, bx, by, bw, bh) => {
          if (!img) return;
          const B = 16; // the white border
          const k = Math.min((bw - 2 * B) / img.width, (bh - 2 * B) / img.height);
          const w = img.width * k;
          const h = img.height * k;
          const ix = bx + (bw - w) / 2;
          const iy = by + (bh - h) / 2;
          x.save();
          x.shadowColor = 'rgba(40, 20, 10, 0.35)';
          x.shadowBlur = 24;
          x.shadowOffsetY = 6;
          x.fillStyle = '#ffffff';
          x.fillRect(ix - B, iy - B, w + 2 * B, h + 2 * B);
          x.restore();
          x.drawImage(img, ix, iy, w, h);
        };
        if (sp.wide) frame(imgs[0], P, P, 2 * W - 2 * P, H - 2 * P);
        else {
          frame(imgs[0], P, P, W - 2 * P, H - 2 * P);
          if (imgs[1]) frame(imgs[1], W + P, P, W - 2 * P, H - 2 * P);
        }
        x.restore();
        pg.t.needsUpdate = true;
      }
    };
    if (!fromFolder) draw(); // (pictures can't go on pages opened straight from the folder)
    const pair = { left: pages[0].t, right: pages[1].t };
    spreadTex.set(n, pair);
    return pair;
  };
  const showPage = (mesh, n, side) => {
    const pair = texFor(n);
    mesh.material.map = pair ? pair[side] : null;
    mesh.material.color.set(pair ? '#ffffff' : '#f6efe2');
    mesh.material.needsUpdate = true;
  };
  const showSpread = () => {
    const s = journal.spread;
    showPage(leftPage, s, 'left');
    showPage(rightPage, s, 'right');
    // let go of spreads far away
    for (const [n, pair] of spreadTex)
      if (Math.abs(n - s) > 3) {
        pair.left.dispose();
        pair.right.dispose();
        spreadTex.delete(n);
      }
    buildSpread(s + 2); // and work out the next ones ahead of time
  };
  // Turns one page forward (n = 1) or back (n = −1)
  const turnPage = async (n) => {
    if (journal.flip || journal.busy) return;
    const s = journal.spread;
    const to = s + n;
    if (to < 0) return;
    journal.busy = true;
    const ok = await buildSpread(to);
    journal.busy = false;
    if (!ok || state !== 'journal' || journal.flip) return;
    if (n > 0) {
      showPage(flipFront, s, 'right');
      showPage(flipBack, to, 'left');
      showPage(rightPage, to, 'right');
    } else {
      showPage(flipFront, to, 'right');
      showPage(flipBack, s, 'left');
      showPage(leftPage, to, 'left');
    }
    flipper.visible = true;
    journal.flip = { n, t: 0, to };
    journal.spread = to;
    showJournalDetail();
  };
  // Lays the book out for how far it's come out and opened (journal.t: 0 on the shelf, 1 open)
  const shapeJournal = () => {
    const o = ease(Math.min(1, Math.max(0, journal.t)));
    const out = Math.min(1, o / 0.45);
    const open = Math.max(0, (o - 0.45) / 0.55);
    const phone = innerWidth <= 760;
    jbook.position.set(0, lerp(NICHE.y - 0.12, 1.55, out), lerp(-0.2, 1.2, out));
    jbook.scale.setScalar(lerp(0.5, phone ? 1.4 : 1.92, out));
    jbook.rotation.x = lerp(0, -0.08, out); // tipped back a little, like holding it
    leftHalf.rotation.y = lerp(Math.PI, 0, open);
    jbook.updateMatrixWorld(true);
  };
  const journalPose = () => {
    const phone = innerWidth <= 760;
    const at = (x, y, z) => new T.Vector3(x, y, z).applyMatrix4(jg.matrixWorld);
    return phone
      ? { pos: at(0, 1.6, 3.1), look: at(0, 1.32, 1.2) }
      : { pos: at(0, 1.6, 2.6), look: at(0, 1.45, 1.2) };
  };

  // ---- Corridors -----------------------------------------------------------------------
  // A corridor starts at a doorway (`start`, on the floor) and runs along `dir`. Paintings
  // hang on alternating walls, right first. Everything is built in the corridor's own
  // directions: forward is −z, right is +x.
  const corridors = [];
  const wallPaint = new T.MeshStandardMaterial({ color: SETTINGS.galleryWall, roughness: 0.95 });
  const corridor = (o) => {
    const { length: L, width: w, height: h } = o;
    const g = new T.Group();
    g.position.copy(o.start);
    g.rotation.y = yawFor(o.dir);
    g.visible = false;
    scene.add(g);
    const mat = o.wall || wallPaint;
    add(
      new T.Mesh(
        new T.PlaneGeometry(w, L).rotateX(-Math.PI / 2).translate(0, 0, -L / 2),
        lit(floorTex(L)),
      ),
      g,
    );
    add(
      new T.Mesh(
        new T.PlaneGeometry(w, L).rotateX(Math.PI / 2).translate(0, h, -L / 2),
        new T.MeshStandardMaterial({ color: '#160c10', roughness: 1 }),
      ),
      g,
    );
    // the side walls, with doorways where other hallways branch off (o.doors: { side, at })
    const doorsOn = (side, c) =>
      (o.doors || []).filter((d) => d.side === side).map((d) => ({ c: c(d.at), ...DOOR }));
    add(
      new T.Mesh(
        wallGeo(
          L,
          h,
          doorsOn('right', (a) => L / 2 - a),
        )
          .rotateY(-Math.PI / 2)
          .translate(w / 2, 0, -L / 2),
        mat,
      ),
      g,
    );
    add(
      new T.Mesh(
        wallGeo(
          L,
          h,
          doorsOn('left', (a) => a - L / 2),
        )
          .rotateY(Math.PI / 2)
          .translate(-w / 2, 0, -L / 2),
        mat,
      ),
      g,
    );
    if (o.lights) stringLights(g, w, h, L, o.lights);
    if (!o.openEnd) add(new T.Mesh(new T.PlaneGeometry(w, h).translate(0, h / 2, -L), mat), g);
    // the wall around the doorway, seen from inside
    add(
      new T.Mesh(
        wallGeo(w, h, [{ c: 0, w: DOOR.w, h: DOOR.h }])
          .rotateY(Math.PI)
          .translate(0, 0, -0.02),
        mat,
      ),
      g,
    );
    const c = { ...o, group: g, pieces: [] };
    // the wall card at the start
    if (o.title) {
      const text = label(
        [
          [o.title, 46, 700],
          ...o.lines
            .filter(Boolean)
            .map((t, i) => [t, i ? 22 : 22, i ? 400 : 500, i ? '#330428' : '#7a3a5a']),
        ],
        720,
        600,
        { pad: 44, gap: 18 },
      );
      const m = flat(text, 1.35, 1.125);
      m.rotation.y = -Math.PI / 2;
      m.position.set(w / 2 - 0.01, 1.6, -2.2);
      g.add(m);
    }
    // the paintings (or photographs), on alternating walls, right first
    const photo = o.kind === 'photo';
    o.paintings.forEach((p, i) => {
      const right = i % 2 === 0;
      const along = (o.first || 4.2) + i * (o.gap || SETTINGS.gap);
      const x = right ? w / 2 - 0.01 : -w / 2 + 0.01;
      hang(c, g, p, x, -along, right ? -Math.PI / 2 : Math.PI / 2, {
        along,
        photo,
        size: o.size,
        tint: o.lights,
      });
    });
    // photographs hang from a wire along each wall
    if (photo)
      for (const x of [w / 2 - 0.03, -w / 2 + 0.03])
        box(0.006, 0.006, L - 1, '#2a2226', x, PHOTO.wire, -L / 2, g);
    g.updateMatrixWorld(true);
    for (const k of c.pieces) {
      k.center = new T.Vector3(0, 1.6, 0.06).applyMatrix4(k.group.matrixWorld);
      k.normal = new T.Vector3(0, 0, 1).transformDirection(k.group.matrixWorld);
    }
    c.end = o.start.clone().addScaledVector(o.dir, L);
    c.hallDoor = o.door || (o.parent && o.parent.hallDoor); // the hall doorway it's behind
    corridors.push(c);
    return c;
  };
  // Sizes a picture to its shape (width ÷ height), long side k.size
  function setShape(k, ratio) {
    const s = k.size;
    const ph = ratio >= 1 ? s / ratio : s;
    const pw = ph * ratio;
    k.pic.scale.set(pw, ph, 1);
    k.wash.scale.set(pw * 2.6, ph * 2.4, 1);
    if (k.plaque && k.plaqueBelow) k.plaque.position.set(0, k.y - ph / 2 - 0.2, 0.01);
    else if (k.plaque) k.plaque.position.x = pw / 2 + 0.3;
    if (!k.string) return k.frame.scale.set(pw + 0.08, ph + 0.08, 1);
    // a photograph: a white border (deeper at the bottom), hung on a string with a clip
    k.frame.scale.set(pw + 0.05, ph + 0.08, 1);
    k.frame.position.y = k.y - 0.015;
    const top = k.y + ph / 2 + 0.025;
    k.string.scale.y = PHOTO.wire - top;
    k.string.position.y = (PHOTO.wire + top) / 2;
    k.clip.position.y = top;
  }
  // "March 2026" (or "18 March 2026" with the day), from "2026-03" or "2026-03-18"
  const when = (date, day) => {
    if (!date) return '';
    const d = new Date(`${date.length === 7 ? `${date}-01` : date}T12:00`);
    const o = { month: 'long', year: 'numeric' };
    if (day && date.length > 7) o.day = 'numeric';
    return d.toLocaleDateString('en-US', o);
  };

  // Hangs one painting or photograph on a wall. `parent` is a group; x, z place the picture
  // on its wall and `turn` faces it into the room. `holder` is the corridor or room it's in.
  const hang = (holder, parent, p, x, z, turn, o) => {
    const pg = new T.Group();
    pg.position.set(x, 0, z);
    pg.rotation.y = turn;
    parent.add(pg);
    const y = o.y || 1.6;
    const frame = o.photo
      ? box(1, 1, 0.01, '#f4efe6', 0, y, 0.02, pg)
      : box(1, 1, 0.05, '#1a0f0a', 0, y, 0.03, pg);
    const pic = new T.Mesh(
      new T.PlaneGeometry(1, 1),
      new T.MeshBasicMaterial({ color: '#3a2a2a', fog: false }),
    );
    pic.position.set(0, y, o.photo ? 0.031 : 0.061);
    pg.add(pic);
    const wash1 = glowPlane(wash, 1, 1);
    wash1.position.set(0, y + 0.05, 0.005);
    if (o.tint) wash1.material.color.set(o.tint);
    pg.add(wash1);
    const k = {
      ...p,
      holder,
      along: o.along,
      group: pg,
      frame,
      pic,
      wash: wash1,
      y,
      size: o.size || SETTINGS.paintingSize,
      // how far back you stand to look at it (computer, phone)
      view: o.view || (o.photo ? [0.95, 1.1] : [1.25, 1.4]),
      folder: o.photo ? 'assets/img/photography/' : 'assets/img/paintings/',
      photo: o.photo,
      plaqueBelow: o.plaqueBelow, // its label under it, not beside it
      low: null,
      full: null,
    };
    if (o.photo) {
      k.string = box(0.008, 1, 0.008, '#2a2226', 0, 0, 0.03, pg);
      k.clip = box(0.05, 0.035, 0.02, '#c9c9d2', 0, 0, 0.04, pg);
    } else {
      const pool1 = glowPlane(pool, 1.6, 1.2);
      pool1.rotation.x = -Math.PI / 2;
      pool1.position.set(0, 0.01, 0.6);
      pg.add(pool1);
      k.plaque = flat(
        label(
          [
            [p.title, 30, 700],
            [p.location || '', 22, 400, '#7a3a5a'],
            [when(p.date), 20, 400, '#7a3a5a'],
          ],
          420,
          190,
          { pad: 26, gap: 4 },
        ),
        0.34,
        0.154,
      );
      k.plaque.position.set(0.8, y - 0.28, 0.01);
      pg.add(k.plaque);
    }
    pic.userData.piece = k;
    targets.push(pic);
    setShape(k, o.photo ? 1.5 : 1.25);
    holder.pieces.push(k);
    return k;
  };

  // A string of little bulbs zigzagging across a corridor's ceiling, from wall to wall
  const stringLights = (parent, w, h, L, color) => {
    const pts = [];
    const span = 1.8; // metres along the corridor for each crossing
    for (let a = 0.5; a < L - 0.3; a += 0.12) {
      const t = (a % span) / span;
      const from = (Math.floor(a / span) % 2 ? 1 : -1) * (w / 2 - 0.08);
      const y = h - 0.12 - Math.sin(t * Math.PI) * 0.35; // it sags in the middle
      pts.push(new T.Vector3(from * (1 - 2 * t), y, -a));
    }
    parent.add(
      new T.Line(
        new T.BufferGeometry().setFromPoints(pts),
        new T.LineBasicMaterial({ color: '#1a1214' }),
      ),
    );
    const bulbs = new T.BufferGeometry().setFromPoints(pts.filter((_, i) => i % 3 === 1));
    const glow = (size, c) =>
      new T.Points(
        bulbs,
        new T.PointsMaterial({
          map: dot,
          color: c,
          size,
          transparent: true,
          blending: T.AdditiveBlending,
          depthWrite: false,
        }),
      );
    parent.add(glow(0.3, color), glow(0.07, '#ffffff'));
  };
  const byDate = (order) => (a, b) =>
    order === 'oldest' ? a.date.localeCompare(b.date) : b.date.localeCompare(a.date);
  const lengthFor = (n) => 4.2 + n * SETTINGS.gap + 2.5;

  // The first gallery, behind the "Painting exhibits" doorway
  const exhibitDoor = places.find((p) => p.door === 'exhibit');
  const exhibitPaintings = (window.PAINTINGS || [])
    .filter(EXHIBIT.show)
    .sort(byDate(EXHIBIT.order));
  const exhibit = corridor({
    id: 'exhibit',
    name: EXHIBIT.title,
    title: EXHIBIT.title,
    lines: EXHIBIT.lines,
    start: new T.Vector3(HALL.left, 0, exhibitDoor.z),
    dir: new T.Vector3(-1, 0, 0),
    width: 3.2,
    height: 3.6,
    length: lengthFor(exhibitPaintings.length),
    paintings: exhibitPaintings,
    openEnd: true,
    door: exhibitDoor,
  });

  // The room at the end of it, where the other galleries branch off
  const JUNCTION = { depth: 6, width: 6.4, height: 4.4 };
  const junction = new T.Group();
  junction.position.copy(exhibit.end);
  junction.rotation.y = yawFor(exhibit.dir);
  scene.add(junction);
  {
    const { depth: jd, width: jw, height: jh } = JUNCTION;
    const slots = {
      'ahead-left': { pos: [-1.75, -jd], dir: [0, -1] },
      'ahead-right': { pos: [1.75, -jd], dir: [0, -1] },
      left: { pos: [-jw / 2, -jd / 2], dir: [-1, 0] },
      right: { pos: [jw / 2, -jd / 2], dir: [1, 0] },
    };
    const used = (name) => ROOMS.some((r) => r.door === name);
    const door = { w: DOOR.w, h: DOOR.h };
    add(
      new T.Mesh(
        new T.PlaneGeometry(jw, jd).rotateX(-Math.PI / 2).translate(0, 0, -jd / 2),
        lit(floorTex(jd)),
      ),
      junction,
    );
    add(
      new T.Mesh(
        new T.PlaneGeometry(jw, jd).rotateX(Math.PI / 2).translate(0, jh, -jd / 2),
        new T.MeshStandardMaterial({ color: '#160c10', roughness: 1 }),
      ),
      junction,
    );
    // the way in from the first gallery
    add(
      new T.Mesh(
        wallGeo(jw, jh, [{ c: 0, w: exhibit.width, h: exhibit.height }]).rotateY(Math.PI),
        wallPaint,
      ),
      junction,
    );
    // the wall ahead, and the two sides
    const ahead = ['ahead-left', 'ahead-right']
      .filter(used)
      .map((n) => ({ c: slots[n].pos[0], ...door }));
    add(new T.Mesh(wallGeo(jw, jh, ahead).translate(0, 0, -jd), wallPaint), junction);
    add(
      new T.Mesh(
        wallGeo(jd, jh, used('left') ? [{ c: 0, ...door }] : [])
          .rotateY(Math.PI / 2)
          .translate(-jw / 2, 0, -jd / 2),
        wallPaint,
      ),
      junction,
    );
    add(
      new T.Mesh(
        wallGeo(jd, jh, used('right') ? [{ c: 0, ...door }] : [])
          .rotateY(-Math.PI / 2)
          .translate(jw / 2, 0, -jd / 2),
        wallPaint,
      ),
      junction,
    );
    // a sign over everything
    const big = flat(sign('Painting exhibits'), 2.2, 0.41);
    big.position.set(0, 3.75, -jd + 0.02);
    junction.add(big);
    const sky = glowSprite('#ffd2a8', 3);
    sky.material.opacity = 0.35;
    sky.position.set(0, jh - 0.2, -jd / 2);
    junction.add(sky);
    junction.updateMatrixWorld(true);
    // each gallery off it
    for (const r of ROOMS) {
      const slot = slots[r.door];
      if (!slot) continue;
      const list = (window.PAINTINGS || []).filter(r.show).sort(byDate(r.order || 'newest'));
      const localStart = new T.Vector3(slot.pos[0], 0, slot.pos[1]);
      const localDir = new T.Vector3(slot.dir[0], 0, slot.dir[1]);
      const c = corridor({
        id: r.title,
        name: r.title,
        title: r.title,
        lines: [`${list.length} paintings · newest first`, r.line],
        start: localStart.clone().applyMatrix4(junction.matrixWorld),
        dir: localDir.clone().transformDirection(junction.matrixWorld).round(),
        width: 2.8,
        height: 3.6,
        length: lengthFor(list.length),
        paintings: list,
        parent: exhibit, // walking back out returns to the branching room
      });
      // its sign over the doorway, and the doorway to click
      const s = flat(sign(`${r.title} · ${list.length}`), 1.5, 0.28);
      const face = new T.Vector3(-slot.dir[0], 0, -slot.dir[1]); // facing back into the room
      s.position.copy(localStart).addScaledVector(face, 0.03).setY(3.05);
      s.rotation.y = Math.atan2(face.x, face.z);
      junction.add(s);
      const hit = new T.Mesh(
        new T.BoxGeometry(DOOR.w, DOOR.h, 0.4),
        new T.MeshBasicMaterial({ visible: false }),
      );
      hit.position.copy(localStart).setY(DOOR.h / 2);
      hit.rotation.y = s.rotation.y;
      hit.userData.corridor = c;
      junction.add(hit);
      targets.push(hit);
      // a button for it at the bottom of the screen, shown in this room
      const b = document.createElement('button');
      b.type = 'button';
      b.textContent = r.title;
      b.addEventListener('click', () => enterCorridor(c));
      roomsNav.appendChild(b);
    }
  }

  // The unmarked hallway near the end of the hall, with a window into the studio
  const studioDoor = places.find((p) => p.door === 'studio');
  const studio = corridor({
    id: 'studio',
    name: 'The studio',
    start: new T.Vector3(HALL.right, 0, studioDoor.z),
    dir: new T.Vector3(1, 0, 0),
    width: 2.2,
    height: 2.9,
    length: 6,
    paintings: [],
    door: studioDoor,
    wall: new T.MeshStandardMaterial({ color: '#1a0c14', roughness: 1 }),
  });
  {
    const g = studio.group;
    const win = new T.Group();
    win.position.set(0, 0, -6 + 0.03);
    g.add(win);
    const view = new T.Mesh(
      new T.PlaneGeometry(1.5, 1.05),
      new T.MeshBasicMaterial({ color: '#ffffff', fog: false }),
    );
    view.position.y = 1.55;
    win.add(view);
    if (!fromFolder) {
      loader.load('experiments/assets/img/studio-window.jpg', (t) => {
        t.colorSpace = T.SRGBColorSpace;
        view.material.map = t;
        view.material.needsUpdate = true;
      });
    }
    for (const x of [-0.75, 0, 0.75]) box(0.05, 1.1, 0.05, '#f1ece4', x, 1.55, 0.02, win);
    for (const y of [1.0, 1.55, 2.1]) box(1.55, 0.05, 0.05, '#f1ece4', 0, y, 0.02, win);
    box(1.6, 0.04, 0.18, '#f1ece4', 0, 0.98, 0.08, win); // the sill
    const g1 = glowSprite('#ff9ec4', 2.2);
    g1.material.opacity = 0.22;
    g1.position.set(0, 1.55, 0.4);
    win.add(g1);
    studio.glow = g1;
    view.userData.window = true;
    targets.push(view);
    g.updateMatrixWorld(true);
    studio.window = new T.Vector3(0, 0, 0).applyMatrix4(view.matrixWorld); // the middle of the window
  }

  // ---- Photography: a hallway with one hallway per set off it --------------------------
  // The sets are the photographs' categories, most photos first (like the photography page).
  // Their doorways zigzag: right, left, right... `STEP` metres apart.
  const photoDoor = places.find((p) => p.door === 'photos');
  const allPhotos = window.PHOTOS || [];
  const sets = [...new Set(allPhotos.flatMap((p) => p.subjects || []))]
    .map((name) => ({ name, photos: allPhotos.filter((p) => p.subjects.includes(name)) }))
    .sort((a, b) => b.photos.length - a.photos.length || a.name.localeCompare(b.name));
  const STEP = 1.9;
  const doorAt = (i) => 4.4 + i * STEP;
  const darkroom = new T.MeshStandardMaterial({ color: '#221619', roughness: 1 });
  const photoHall = corridor({
    id: 'photos',
    name: 'Photography',
    title: 'Photography',
    lines: [
      `${sets.length} sets · ${allPhotos.length} photographs`,
      'Each set has its own hallway. Film and digital: the city, my friends, and light doing interesting things.',
    ],
    start: new T.Vector3(HALL.right, 0, photoDoor.z),
    dir: new T.Vector3(1, 0, 0),
    width: 3,
    height: 3.4,
    length: doorAt(sets.length - 1) + 2.6,
    paintings: [],
    door: photoDoor,
    doors: sets.map((s, i) => ({ side: i % 2 ? 'left' : 'right', at: doorAt(i) })),
    lights: PHOTO_LIGHTS.default,
    wall: darkroom,
  });
  sets.forEach((set, i) => {
    const at = doorAt(i);
    const side = i % 2 ? -1 : 1; // right or left of the hallway
    const g = photoHall.group;
    const local = new T.Vector3((side * photoHall.width) / 2, 0, -at);
    const c = corridor({
      id: `photos-${set.name}`,
      name: set.name,
      title: set.name,
      lines: [`${set.photos.length} photographs · newest first`],
      start: local.clone().applyMatrix4(g.matrixWorld),
      dir: new T.Vector3(side, 0, 0).transformDirection(g.matrixWorld).round(),
      width: 2.4,
      height: 3,
      length: PHOTO.first + set.photos.length * PHOTO.gap + 1.8,
      paintings: [...set.photos].sort(byDate('newest')),
      kind: 'photo',
      first: PHOTO.first,
      gap: PHOTO.gap,
      size: PHOTO.size,
      lights: PHOTO_LIGHTS[set.name] || PHOTO_LIGHTS.default,
      wall: darkroom,
      parent: photoHall,
      parentAlong: at,
    });
    // its sign, sticking out from the wall over the doorway so you can read it from down
    // the hallway (one each way), and the doorway to click
    const words = sign(`${set.name} · ${set.photos.length}`);
    for (const turn of [0, Math.PI]) {
      const s = flat(words, 1.05, 0.2);
      s.position.set(
        side * (photoHall.width / 2 - 0.55),
        DOOR.h + 0.28,
        -at + (turn ? -0.01 : 0.01),
      );
      s.rotation.y = turn;
      g.add(s);
    }
    const hit = new T.Mesh(
      new T.BoxGeometry(0.4, DOOR.h, DOOR.w),
      new T.MeshBasicMaterial({ visible: false }),
    );
    hit.position.copy(local).setY(DOOR.h / 2);
    hit.userData.corridor = c;
    g.add(hit);
    targets.push(hit);
  });

  // ---- The square room of large paintings ----------------------------------------------
  // A short corridor opens into it. Inside you look around freely (see "In the square room").
  const squareDoor = places.find((p) => p.door === 'square');
  const sqPaintings = (window.PAINTINGS || []).filter(SQUARE.show).sort(byDate('oldest'));
  const sqHall = corridor({
    id: 'square',
    name: SQUARE.title,
    title: SQUARE.title,
    lines: [`${sqPaintings.length} paintings`, SQUARE.line],
    start: new T.Vector3(HALL.left, 0, squareDoor.z),
    dir: new T.Vector3(-1, 0, 0),
    width: 2.8,
    height: 3.6,
    length: 5,
    paintings: [],
    openEnd: true,
    door: squareDoor,
  });
  const room = new T.Group(); // its own directions: you come in at z = 0, facing −z
  room.position.copy(sqHall.end);
  room.rotation.y = yawFor(sqHall.dir);
  room.visible = false;
  scene.add(room);
  const sq = {
    isRoom: true,
    name: SQUARE.title,
    group: room,
    pieces: [],
    pos: new T.Vector3(0, HALL.eye, -1.6), // where you stand, in the room's directions
    goal: new T.Vector3(0, HALL.eye, -1.6),
    yaw: 0, // looking left (+) or right (−)
    yawGoal: 0,
    pitch: 0, // looking up (+) or down (−)
    pitchGoal: 0,
  };
  sqHall.square = sq;
  {
    const S = SQUARE.size;
    const H = SQUARE.height;
    const floor = new T.Mesh(
      new T.PlaneGeometry(S, S).rotateX(-Math.PI / 2).translate(0, 0, -S / 2),
      lit(floorTex(S)),
    );
    floor.userData.floor = true;
    targets.push(floor);
    add(floor, room);
    add(
      new T.Mesh(
        new T.PlaneGeometry(S, S).rotateX(Math.PI / 2).translate(0, H, -S / 2),
        new T.MeshStandardMaterial({ color: '#160c10', roughness: 1 }),
      ),
      room,
    );
    // the four walls, each a group facing into the room: ahead, right, behind (with the
    // doorway), left. Paintings go round them in that order.
    const walls = [
      [0, -S, 0],
      [S / 2, -S / 2, -Math.PI / 2],
      [0, 0, Math.PI],
      [-S / 2, -S / 2, Math.PI / 2],
    ].map(([x, z, turn], i) => {
      const wg = new T.Group();
      wg.position.set(x, 0, z);
      wg.rotation.y = turn;
      room.add(wg);
      const doors = i === 2 ? [{ c: 0, w: sqHall.width, h: sqHall.height }] : [];
      add(new T.Mesh(wallGeo(S, H, doors), wallPaint), wg);
      return wg;
    });
    const per = Math.ceil(sqPaintings.length / 4) || 1; // paintings on each wall
    sqPaintings.forEach((p, i) => {
      const x = (((i % per) + 0.5) / per - 0.5) * S;
      hang(sq, walls[Math.floor(i / per)], p, x, 0.01, 0, {
        size: SQUARE.paintingSize,
        y: 1.95,
        view: [2.7, 3.3],
        plaqueBelow: true,
      });
    });
    const sky = glowSprite('#ffd2a8', 6);
    sky.material.opacity = 0.3;
    sky.position.set(0, H - 0.2, -S / 2);
    room.add(sky);
    room.updateMatrixWorld(true);
    for (const k of sq.pieces) {
      k.center = new T.Vector3(0, k.y, 0.06).applyMatrix4(k.group.matrixWorld);
      k.normal = new T.Vector3(0, 0, 1).transformDirection(k.group.matrixWorld);
    }
    sq.start = new T.Vector3(0, 0, 0).applyMatrix4(room.matrixWorld);
    sq.end = new T.Vector3(0, 0, -S).applyMatrix4(room.matrixWorld);
  }
  const holders = [...corridors, sq]; // everything with pictures in it

  // ---- Light ---------------------------------------------------------------------------
  const hemi = new T.HemisphereLight('#ffe2c4', '#3a1a0a', 2.2);
  scene.add(hemi);
  const lantern = new T.PointLight('#ffb46b', 0, 8, 1.2);
  lantern.position.set(MID, HALL.eye, START_Z - 2);
  scene.add(lantern);
  let lanternPower = 0;
  let lanternWant = 0;
  const flame = glowSprite('#ffc27a', 0.35);
  scene.add(flame);
  const lanternGoal = lantern.position.clone();
  // the galleries' soft light, which follows you around inside them
  const roomLight = new T.PointLight('#ffd2a8', 0, 16, 1);
  scene.add(roomLight);

  // ---- The found counter ---------------------------------------------------------------
  const counted = places.filter((p) => !p.secret);
  foundCount.textContent = `0 of ${counted.length} found`;
  const dots = new Map();
  for (const p of counted) {
    const b = document.createElement('button');
    b.type = 'button';
    b.textContent = '?';
    b.title = 'Not found yet';
    b.setAttribute('aria-label', 'Something you have not found yet');
    b.disabled = true;
    b.addEventListener('click', () => choose(p.key));
    foundNav.appendChild(b);
    dots.set(p, b);
  }
  let toastTimer;
  const say = (text, ms = 2200) => {
    toast.textContent = text;
    toast.classList.add('show');
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => toast.classList.remove('show'), ms);
  };
  const find = (p) => {
    if (!p || p.found) return;
    p.found = true;
    const b = dots.get(p);
    if (!b) return; // secret places just stay found
    b.textContent = p.name;
    b.title = p.name;
    b.setAttribute('aria-label', `Go to ${p.name}`);
    b.disabled = false;
    b.classList.add('on');
    const count = counted.filter((x) => x.found).length;
    foundCount.textContent = `${count} of ${counted.length} found`;
    if (count === counted.length) say('You found everything in the archive');
    else say(p.door ? `You found a doorway: ${p.name}` : `You found ${p.name}`);
  };

  // ---- Where you are -------------------------------------------------------------------
  // painting → entering → hall ⇄ niche, hall ⇄ corridor ⇄ piece, corridor ⇄ square (the
  // square room) ⇄ piece, studio window → the studio, desk → the website
  // ('moving' while the camera glides from one to the next)
  let state = 'painting';
  let enterT = 0;
  let hallZ = START_Z; // how far down the hall
  let hallGoal = START_Z;
  let cur = null; // the corridor you're in
  let along = 1.4; // how far into it
  let alongGoal = 1.4;
  let current = null; // the open niche or painting
  const clampHall = (z) => Math.max(END_Z, Math.min(BACK_Z, z));
  // how far you can walk into a corridor: the first one runs into the branching room, and
  // the square room's runs into the room
  const maxAlong = (c) =>
    c === exhibit || c.square ? c.length + 0.4 : c.length - (c === studio ? 1.6 : 2.2);

  // `facing` turns you around: 0 looks ahead (down the hall, further into a corridor), π
  // looks back the way you came
  let facing = 0;
  let facingGoal = 0;
  const facingDir = new T.Vector3();
  const UP = new T.Vector3(0, 1, 0);
  const pose = () => ({ pos: new T.Vector3(), look: new T.Vector3() });
  const hallPose = (out = pose()) => {
    out.pos.set(MID, HALL.eye, hallZ);
    facingDir.set(0, 0, -1).applyAxisAngle(UP, facing);
    out.look
      .copy(out.pos)
      .addScaledVector(facingDir, 4)
      .setY(HALL.eye - 0.05);
    return out;
  };
  const corridorPose = (c, d, out = pose()) => {
    out.pos.copy(c.start).addScaledVector(c.dir, d).setY(HALL.eye);
    facingDir.copy(c.dir).applyAxisAngle(UP, facing);
    out.look
      .copy(out.pos)
      .addScaledVector(facingDir, 4)
      .setY(HALL.eye - 0.05);
    return out;
  };
  const doorPose = (door) => ({
    pos: new T.Vector3(MID, HALL.eye, door.z),
    look: new T.Vector3(door.side === 'left' ? HALL.left - 4 : HALL.right + 4, HALL.eye, door.z),
  });
  // standing in front of a picture (a little further back on a phone)
  const piecePose = (k) => ({
    pos: k.center
      .clone()
      .addScaledVector(k.normal, k.view[innerWidth <= 760 ? 1 : 0])
      .setY(1.6),
    // on a phone, look a little below it, so it sits above the card
    look: k.center.clone().setY(k.center.y - (innerWidth <= 760 ? k.size * 0.22 : 0)),
  });
  // in the square room: where you stand and the way you look, from sq
  const sqLook = new T.Vector3();
  const sqPose = (out = pose()) => {
    out.pos.copy(sq.pos).applyMatrix4(room.matrixWorld);
    const c = Math.cos(sq.pitch);
    sqLook.set(-Math.sin(sq.yaw) * c, Math.sin(sq.pitch), -Math.cos(sq.yaw) * c);
    out.look.copy(sq.pos).addScaledVector(sqLook, 4).applyMatrix4(room.matrixWorld);
    return out;
  };
  // in front of a niche, a little to one side so the panel doesn't cover it
  const nichePose = (p) => {
    const ps = { pos: p.center.clone().addScaledVector(p.out, 2.2), look: p.center.clone() };
    const dir = new T.Vector3().subVectors(ps.look, ps.pos).normalize();
    const right = new T.Vector3().crossVectors(dir, new T.Vector3(0, 1, 0));
    if (innerWidth <= 760) {
      ps.pos.y -= 0.45;
      ps.look.y -= 0.45;
    } else {
      ps.pos.addScaledVector(right, 0.5);
      ps.look.addScaledVector(right, 0.5);
    }
    return ps;
  };

  // A smooth move of the camera from where it is to a pose; `then` is the state to end in,
  // or a function to call
  const view = pose();
  const from = pose();
  let to = pose();
  let tween = 1;
  let tweenTime = 1.1;
  let then = null;
  const goTo = (target, next, seconds = 1.1) => {
    from.pos.copy(view.pos);
    from.look.copy(view.look);
    to = target;
    tween = 0;
    tweenTime = reduce ? 0.01 : seconds;
    then = next;
    state = 'moving';
  };
  const arrive = () => {
    const next = then;
    then = null;
    if (typeof next === 'function') next();
    else state = next;
  };
  // A quick fade to dark and back, for long jumps (like "Back to the hall")
  const jump = (go) => {
    fade.classList.add('on');
    setTimeout(
      () => {
        go();
        view.pos.copy(to.pos);
        view.look.copy(to.look);
        tween = 1;
        arrive();
        fade.classList.remove('on');
      },
      reduce ? 0 : 450,
    );
  };

  // ---- What you can do -----------------------------------------------------------------
  const hints = {
    hall: touch
      ? 'Swipe up to walk · drag sideways to look'
      : 'Scroll to walk · ↻ turns you around · move your light over the shelves',
    gallery: touch ? 'Swipe to walk · tap a painting' : 'Scroll to walk · click a painting',
    photos: touch ? 'Swipe to walk · tap a photograph' : 'Scroll to walk · click a photograph',
    rooms: 'Choose a room',
    books: touch ? 'Swipe for the next book' : 'Scroll (or use the arrows) for the next book',
    journal: touch ? 'Swipe to turn the pages' : 'Scroll, or click a page, to turn it',
    studio: touch ? 'Tap the window' : 'Click the window',
    square: touch
      ? 'Drag to look around · tap the floor to walk · tap a painting'
      : 'Drag to look around · click the floor to walk · click a painting',
  };
  const showHint = (k) => {
    hint.textContent = hints[k];
    hint.hidden = false;
    hint.classList.remove('gone');
  };
  const closePanels = () => {
    document.body.classList.remove('bare');
    sheet.hidden = true;
    card.hidden = true;
    detail.hidden = true;
    jentry.hidden = true;
    card.classList.remove('more');
    $('piece-more').textContent = 'More';
    lidWant = 0; // the chest closes
    journal.want = 0; // the journal closes and goes back on its shelf
    scroll.want = 0; // and the scroll rolls up
    monitorWant = 0; // and the monitor turns back
    document.body.classList.remove('at-computer');
    reading = null;
    document.body.classList.remove('reading');
    document.body.classList.remove('open');
  };
  function choose(key) {
    const p = places.find((x) => x.key === key);
    if (!p || state === 'painting' || state === 'entering') return;
    find(p);
    const go = () =>
      p.door
        ? enterCorridor(corridors.find((c) => c.door === p))
        : p.key === 'library'
          ? openChest()
          : p.key === 'engineering'
            ? openScroll()
            : p.key === 'journal'
              ? openJournal()
              : openNiche(p);
    if (state === 'hall' || state === 'niche') return go();
    // from somewhere else: back to the hall first
    backToHall(go);
  }
  function openNiche(p) {
    closePanels();
    hallZ = hallGoal = clampHall(p.z + 0.4);
    current = p;
    goTo(nichePose(p), 'niche');
    sheetBody.innerHTML = PANELS[p.key]();
    sheet.hidden = false;
    document.body.classList.add('open');
    leave.hidden = false;
    leave.focus({ preventScroll: true });
  }
  // Into a corridor: from the hall, turn to face the doorway first; from another corridor or
  // the branching room, walk straight in
  function enterCorridor(c) {
    closePanels();
    current = null;
    cur = c;
    along = alongGoal = 1.4;
    facing = facingGoal = 0;
    leave.hidden = false;
    document.body.classList.add('in-gallery');
    const inside = () => {
      state = 'corridor';
      showHint(c === studio ? 'studio' : c.lights ? 'photos' : 'gallery');
    };
    if (!c.parent) {
      hallZ = hallGoal = clampHall(c.door.z);
      goTo(doorPose(c.door), () => goTo(corridorPose(c, 1.4), inside, 1.4), 1);
    } else goTo(corridorPose(c, 1.4), inside, 1.6);
  }
  // Walking back out of a corridor's doorway: into the hall, or the corridor it branches off
  function exitCorridor() {
    const c = cur;
    if (!c.parent) return backToHall();
    cur = c.parent;
    along = alongGoal = c.parentAlong || maxAlong(cur);
    facing = facingGoal = 0;
    goTo(corridorPose(cur, along), 'corridor', 1.4);
  }
  function backToHall(next) {
    const deep = state === 'square' || (current && current.holder === sq);
    closePanels();
    current = null;
    leave.hidden = true;
    document.body.classList.remove('in-gallery', 'in-square');
    const done = () => {
      state = 'hall';
      cur = null;
      showHint('hall');
      if (typeof next === 'function') next();
    };
    if (libRoom.visible)
      // back up out of the library room
      return jump(() => {
        libRoom.visible = false;
        to = hallPose();
        then = done;
      });
    if (!cur) return goTo(hallPose(), done, 1);
    const c = cur;
    if (!c.parent && along < 6 && !deep) {
      // close to the doorway: walk out and turn down the hall
      hallZ = hallGoal = clampHall(c.door.z + 0.4);
      goTo(
        corridorPose(c, 0.3),
        () => {
          facing = facingGoal = 0;
          goTo(hallPose(), done, 1);
        },
        0.8,
      );
    } else {
      // deeper in: a quick fade back to the doorway it's behind
      hallZ = hallGoal = clampHall(c.hallDoor.z + 0.4);
      jump(() => {
        facing = facingGoal = 0;
        to = hallPose();
        then = done;
      });
    }
  }
  function openPiece(k) {
    if (current && current.pic) dropFull(current);
    current = k;
    if (!k.holder.isRoom) along = alongGoal = Math.min(maxAlong(k.holder), k.along);
    goTo(piecePose(k), 'piece', 1);
    hint.classList.add('gone');
    card.classList.remove('more');
    $('piece-more').textContent = 'More';
    loadFull(k);
    card.hidden = false;
    $('piece-title').textContent = k.title || 'Untitled';
    const where = k.photo ? [k.camera, k.film] : [k.location];
    $('piece-where').textContent = [...where, when(k.date, true)].filter(Boolean).join(' · ');
    const list = k.holder.pieces;
    $('piece-count').textContent = `${list.indexOf(k) + 1} of ${list.length}`;
    $('piece-beyond').hidden = !!k.photo; // paintings only
    card.classList.toggle('painting', !k.photo);
  }
  const step = (n) => {
    if (state === 'books' || state === 'journal') return detailStep(n);
    const list = current.holder.pieces;
    openPiece(list[(list.indexOf(current) + n + list.length) % list.length]);
  };
  // ---- The library and the journal: opening them, and the box below ------------------
  function openChest() {
    closePanels();
    current = null;
    hallZ = hallGoal = clampHall(libPlace.z + 0.2);
    facing = facingGoal = 0;
    lidWant = 1;
    leave.hidden = false;
    document.body.classList.add('reading');
    goTo(
      chestPose(),
      () =>
        jump(() => {
          // and down into the room
          libRoom.visible = true;
          lib.wide = innerWidth <= 760 ? 0.62 : 2.05;
          libLayout(true);
          to = libPose();
          then = () => {
            state = 'books';
            showHint('books');
            showBookDetail();
          };
        }),
      1.1,
    );
  }
  function openJournal() {
    closePanels();
    current = null;
    hallZ = hallGoal = clampHall(jPlace.z + 0.3);
    facing = facingGoal = 0;
    journal.want = 1;
    leave.hidden = false;
    document.body.classList.add('reading');
    buildSpread(1).then(showSpread);
    goTo(
      journalPose(),
      () => {
        state = 'journal';
        showHint('journal');
        showJournalDetail();
      },
      1.5,
    );
  }
  // The box below (outlined in blue): the book in the middle...
  function showBookDetail() {
    const b = shelf[lib.at];
    detail.hidden = false;
    detail.className = 'detail';
    $('detail-count').textContent = `${lib.at + 1} of ${shelf.length} · ${b.shelf}`;
    $('detail-body').innerHTML = `<h2>${esc(b.title)}</h2><p class="meta">${esc(
      [b.author, b.publisher, b.subject, b.lang].filter(Boolean).join(' · '),
    )}</p><p class="text">${esc(b.note || 'No note for this one yet.')}</p>`;
    $('detail-more').hidden = true;
    $('detail-prev').disabled = lib.at === 0;
    $('detail-next').disabled = lib.at === shelf.length - 1;
  }
  // ...or, for the journal, the entries you're looking at and the buttons
  function showJournalDetail() {
    const s = journal.spread;
    const sp = spreads[s];
    detail.hidden = false;
    detail.className = 'detail slim';
    const here = sp ? [...new Set(sp.at.map((i) => items[i].e))] : [];
    $('detail-count').textContent = here
      .map((e) => `${when(e.date, true)} · ${e.title || e.type}`)
      .join('   ·   ');
    $('detail-body').innerHTML = '';
    $('detail-more').hidden = !sp;
    $('detail-prev').disabled = s === 0;
    $('detail-next').disabled = !!sp && spreads.length === s + 1 && used.size >= items.length;
  }
  // The pop-out with an entry's words (and, on a computer, its picture large beside them)
  const jentry = $('jentry');
  let popAt = 0; // the picture in the pop-out (its number in `items`)
  const openEntry = (i) => {
    const sp = spreads[journal.spread];
    if (i === undefined && !sp) return;
    popAt = Math.max(0, Math.min(items.length - 1, i === undefined ? sp.at[0] : i));
    const { e, src } = items[popAt];
    $('jentry-img').src = `assets/img/journal/${src}`;
    $('jentry-img').alt = e.title || e.type;
    // the words of this picture's entry only
    $('jentry-text').innerHTML = `<article><p class="meta">${popAt + 1} of ${items.length} · ${esc(
      [when(e.date, true), e.type, e.location].filter(Boolean).join(' · '),
    )}</p><h2>${esc(e.title || e.type)}</h2><p class="words">${esc(
      e.caption && e.caption !== e.title ? e.caption : '',
    )}</p></article>`;
    $('jentry-text').scrollTop = 0;
    $('jentry-prev').disabled = popAt === 0;
    $('jentry-next').disabled = popAt === items.length - 1;
    if (jentry.hidden) {
      jentry.hidden = false;
      $('jentry-close').focus({ preventScroll: true });
    }
  };
  // Closing: the book opens at the spread with the last picture you looked at (if it's been
  // laid out already)
  const closeEntry = () => {
    jentry.hidden = true;
    const n = spreads.findIndex((sp) => sp.at.includes(popAt));
    if (n >= 0 && n !== journal.spread && !journal.flip) {
      journal.spread = n;
      showSpread();
      showJournalDetail();
    }
  };
  $('jentry-close').addEventListener('click', closeEntry);
  $('jentry-prev').addEventListener('click', () => openEntry(popAt - 1));
  $('jentry-next').addEventListener('click', () => openEntry(popAt + 1));
  jentry.addEventListener('click', (e) => e.target === jentry && closeEntry());
  // on a phone, swipe across the picture for the next one
  let popTouch = null;
  $('jentry-img').addEventListener('touchstart', (e) => (popTouch = e.touches[0].clientX), {
    passive: true,
  });
  $('jentry-img').addEventListener('touchend', (e) => {
    const dx = e.changedTouches[0].clientX - popTouch;
    if (popTouch !== null && Math.abs(dx) > 50) openEntry(popAt + (dx < 0 ? 1 : -1));
    popTouch = null;
  });
  $('detail-more').addEventListener('click', () => openEntry());
  const detailStep = (n) => (state === 'journal' ? turnPage(n) : libStep(n));
  $('detail-prev').addEventListener('click', () => detailStep(-1));
  $('detail-next').addEventListener('click', () => detailStep(1));

  const backToGallery = () => {
    card.hidden = true;
    document.body.classList.remove('bare');
    card.classList.remove('more');
    const inRoom = current && current.holder === sq;
    if (current && current.pic) dropFull(current);
    current = null;
    if (inRoom) goTo(sqPose(), 'square', 0.9);
    else goTo(corridorPose(cur, along), 'corridor', 0.9);
  };

  // ---- In the square room --------------------------------------------------------------
  // You stand anywhere inside it and look any way: drag to look, scroll or the arrow keys to
  // walk the way you face, click (or tap) the floor to walk to that spot.
  function enterSquare() {
    sq.pos.set(0, HALL.eye, -1.6);
    sq.goal.copy(sq.pos);
    sq.yaw = sq.yawGoal = 0;
    sq.pitch = sq.pitchGoal = 0;
    document.body.classList.add('in-square');
    goTo(
      sqPose(),
      () => {
        state = 'square';
        showHint('square');
      },
      1.2,
    );
  }
  // Back out through the doorway, facing the hall
  function leaveSquare() {
    document.body.classList.remove('in-square');
    facing = facingGoal = Math.PI;
    along = alongGoal = sqHall.length - 1.2;
    goTo(corridorPose(sqHall, along), 'corridor', 0.9);
  }
  // Keeps where you're heading inside the walls (or the doorway, which leads back out)
  const clampSquare = () => {
    const g = sq.goal;
    const half = SQUARE.size / 2 - 1.6; // keep back from the walls, to see the paintings
    g.x = Math.max(-half, Math.min(half, g.x));
    g.z = Math.max(-SQUARE.size + 1.6, Math.min(Math.abs(g.x) < 1 ? 0.5 : -1.2, g.z));
    if (g.z > 0.2) leaveSquare();
  };
  const walkSquare = (forward, sideways = 0) => {
    sq.goal.x += -Math.sin(sq.yaw) * forward + Math.cos(sq.yaw) * sideways;
    sq.goal.z += -Math.cos(sq.yaw) * forward - Math.sin(sq.yaw) * sideways;
    clampSquare();
    hint.classList.add('gone');
  };
  let drag = null;
  canvas.addEventListener('pointerdown', (e) => {
    if (state === 'square') drag = { x: e.clientX, y: e.clientY };
  });
  addEventListener('pointermove', (e) => {
    if (!drag || state !== 'square') return;
    // like grabbing the view: drag right and it turns left
    const dx = e.clientX - drag.x;
    sq.yawGoal += dx * (touch ? -0.005 : 0.005); // a phone: drag right, look right
    // on a phone, up and down walks (the way you're looking); with a mouse, it looks up and down
    if (touch) walkSquare(-(e.clientY - drag.y) * 0.012);
    else sq.pitchGoal = Math.max(-0.5, Math.min(0.5, sq.pitchGoal + (e.clientY - drag.y) * 0.004));
    drag = { x: e.clientX, y: e.clientY };
    if (Math.abs(dx) > 2) hint.classList.add('gone');
  });
  addEventListener('pointerup', () => (drag = null));
  addEventListener('pointercancel', () => (drag = null));

  // Into the window: glide straight at it until the view of the studio fills the screen
  // then the studio page opens on that same view and it comes to life
  function toStudio() {
    state = 'moving';
    // so the view isn't washed out up close
    studio.glow.visible = false;
    flame.visible = false;
    const ps = {
      pos: studio.window.clone().addScaledVector(studio.dir, -1.15),
      look: studio.window.clone().addScaledVector(studio.dir, 2),
    };
    goTo(
      ps,
      () => {
        fade.classList.add('on', 'studio');
        setTimeout(
          () => (location.href = 'experiments/room.html?from=archivist'),
          reduce ? 0 : 900,
        );
      },
      2.2,
    );
  }
  // Coming back with the browser's Back button: undo the glide and stand in the hall
  addEventListener('pageshow', (e) => {
    if (!e.persisted || state !== 'moving') return;
    fade.classList.remove('on', 'studio');
    flame.visible = true;
    studio.glow.visible = true;
    backToHall();
  });

  leave.addEventListener('click', () => backToHall());
  $('piece-close').addEventListener('click', backToGallery);
  $('piece-prev').addEventListener('click', () => step(-1));
  $('piece-next').addEventListener('click', () => step(1));

  // Walking: the wheel, a swipe or the keys move you forward or back the way you're facing
  // (↻ turns you round)
  let turnedOnce = false;
  const walk = (d) => {
    const way = facingGoal > 1.5 ? -1 : 1;
    if (state === 'hall') {
      hallGoal = clampHall(hallGoal - d * way);
      // backing up to the start: there's something behind you
      if (d < 0 && way > 0 && !turnedOnce && hallGoal >= BACK_Z - 0.05) {
        turnedOnce = true;
        say('Turn around (↻): there’s a computer behind you', 3500);
      }
    } else if (state === 'corridor') {
      alongGoal += d * 0.5 * way; // slower in the galleries
      if (alongGoal < 0.5) return exitCorridor();
      alongGoal = Math.min(maxAlong(cur), alongGoal);
      if (cur.square && alongGoal > cur.length - 0.3) return enterSquare();
    } else if (state === 'square') return walkSquare(d * 0.35);
    else if (state === 'books' || state === 'journal') {
      // a notch of the wheel (or a bit of a swipe) is one book, or one page
      const acc = state === 'books' ? lib : journal;
      acc.swipe += d;
      while (Math.abs(acc.swipe) >= 1) {
        const n = Math.sign(acc.swipe);
        acc.swipe -= n;
        detailStep(n);
      }
      return;
    } else if (state === 'piece') return backToGallery();
    else return;
    hint.classList.add('gone');
  };
  addEventListener(
    'wheel',
    (e) => {
      if (state === 'painting') {
        if (e.deltaY > 0) enter();
        return;
      }
      if (
        sheet.contains(e.target) ||
        card.contains(e.target) ||
        mapBox.contains(e.target) ||
        !jentry.hidden
      )
        return;
      walk(e.deltaY * 0.012);
    },
    { passive: true },
  );
  // A swipe: up and down walks; sideways looks around (springing back when you let go), or
  // turns the ring of books. Which one is decided by the way the finger first moves.
  let touchAt = null;
  let touchLook = 0;
  canvas.addEventListener(
    'touchstart',
    (e) => {
      const t = e.touches[0];
      touchAt = { x: t.clientX, y: t.clientY, x0: t.clientX, y0: t.clientY, axis: null };
    },
    { passive: true },
  );
  canvas.addEventListener(
    'touchmove',
    (e) => {
      if (!touchAt || state === 'square') return; // there, dragging looks and walks (above)
      const t = e.touches[0];
      if (!touchAt.axis) {
        const dx = t.clientX - touchAt.x0;
        const dy = t.clientY - touchAt.y0;
        if (Math.hypot(dx, dy) < 10) return;
        touchAt.axis = Math.abs(dx) > Math.abs(dy) ? 'x' : 'y';
      }
      if (state === 'books' || state === 'journal')
        // (the library: swipe right and the book goes right, onto the stacks you've seen)
        walk(
          (touchAt.axis === 'x'
            ? (state === 'books' ? -1 : 1) * (touchAt.x - t.clientX)
            : touchAt.y - t.clientY) * 0.008, // about one book (or page) per swipe
        );
      else if (touchAt.axis === 'y') walk((touchAt.y - t.clientY) * 0.03);
      else touchLook = Math.max(-1, Math.min(1, (touchAt.x0 - t.clientX) * 0.004)); // drag right, look right
      touchAt.x = t.clientX;
      touchAt.y = t.clientY;
    },
    { passive: true },
  );
  const touchEnd = () => {
    touchAt = null;
    touchLook = 0;
  };
  canvas.addEventListener('touchend', touchEnd);
  canvas.addEventListener('touchcancel', touchEnd);
  addEventListener('keydown', (e) => {
    if (document.querySelector('.lb:not([hidden])')) return; // the pop-out has its own keys
    if (!jentry.hidden) {
      if (e.key === 'Escape') closeEntry();
      if (e.key === 'ArrowRight') openEntry(popAt + 1);
      if (e.key === 'ArrowLeft') openEntry(popAt - 1);
      return;
    }
    if (e.key === 'Escape') {
      if (state === 'piece') return backToGallery();
      if (['niche', 'corridor', 'square', 'books', 'journal', 'scroll', 'computer'].includes(state))
        return backToHall();
    }
    if (state === 'painting' && ['Enter', 'ArrowDown', ' '].includes(e.key)) return enter();
    const browsing = ['piece', 'books', 'journal'].includes(state);
    if (browsing && e.key === 'ArrowRight') return step(1);
    if (browsing && e.key === 'ArrowLeft') return step(-1);
    if (state === 'square') {
      const turn = { ArrowLeft: 0.3, ArrowRight: -0.3 }[e.key];
      if (turn) return (sq.yawGoal += turn);
      const side = { a: -1, d: 1 }[e.key];
      if (side) return walkSquare(0, side * 0.7);
    }
    const keys = { ArrowUp: 2, w: 2, ArrowDown: -2, s: -2, PageDown: -6, PageUp: 6 };
    if (keys[e.key]) walk(keys[e.key]);
  });

  // The pointer: where the lantern shines, and what gets clicked
  const ray = new T.Raycaster();
  const pointer = new T.Vector2(0, 0);
  let pointerSeen = false;
  const aim = (e) => {
    pointer.set((e.clientX / innerWidth) * 2 - 1, -(e.clientY / innerHeight) * 2 + 1);
    pointerSeen = true;
  };
  addEventListener('pointermove', aim);
  let downAt = null;
  canvas.addEventListener('pointerdown', (e) => {
    aim(e);
    downAt = [e.clientX, e.clientY];
  });
  const visibleTargets = () => targets.filter((t) => t.parent && isShown(t));
  const isShown = (o) => {
    for (let x = o; x; x = x.parent) if (!x.visible && x !== o) return false;
    return true;
  };
  canvas.addEventListener('pointerup', (e) => {
    if (!downAt || Math.hypot(e.clientX - downAt[0], e.clientY - downAt[1]) > 8) return;
    ray.setFromCamera(pointer, camera);
    const hit = ray.intersectObjects(visibleTargets())[0];
    if (!hit || hit.distance > (state === 'square' ? 20 : 12)) return;
    const u = hit.object.userData;
    if (touch && state === 'piece' && u.piece === current)
      return document.body.classList.toggle('bare');
    if (u.place && state === 'hall') choose(u.place);
    else if (u.desk && state === 'hall') openDesk();
    else if (u.keyboard && touch && state === 'computer') location.href = fullSite.href;
    else if (u.jpage && state === 'journal') {
      const sp = spreads[journal.spread];
      if (sp) openEntry(sp.wide || u.jpage === 'L' ? sp.at[0] : sp.at[1]);
    } else if (u.corridor && state === 'corridor') enterCorridor(u.corridor);
    else if (u.piece && ['corridor', 'piece', 'square'].includes(state)) openPiece(u.piece);
    else if (u.window && state === 'corridor') toStudio();
    else if (u.floor && state === 'square') {
      // walk to that spot
      const at = room.worldToLocal(hit.point.clone());
      sq.goal.set(at.x, HALL.eye, at.z);
      clampSquare();
    }
  });

  // ---- The engineering scroll ---------------------------------------------------------
  // Opening Engineering pulls a scroll out of its niche and unrolls it in front of you; once
  // it faces you, the real engineering page (engineering.html) is laid over the paper, so you
  // can scroll it, click its links and go on to other pages, all inside the hall.
  const engPlace = places.find((p) => p.key === 'engineering');
  const scrollG = new T.Group(); // the niche's directions: x along the wall, z out into the hall
  scrollG.position.copy(engPlace.group.position).setY(0);
  scrollG.rotation.y = engPlace.group.rotation.y;
  scene.add(scrollG);
  const scroll = { t: 0, want: 0, w: 1.9, h: 1.75 }; // t: 0 rolled up in the niche, 1 open
  const roll = new T.Group(); // the whole scroll: moves out of the niche, then unrolls
  scrollG.add(roll);
  const paper = new T.Mesh(
    new T.PlaneGeometry(1, 1),
    new T.MeshStandardMaterial({ color: '#f3ede2', emissive: '#f3ede2', emissiveIntensity: 0.35 }),
  );
  roll.add(paper);
  const roller = () => {
    const r = new T.Group();
    const rod = new T.Mesh(
      new T.CylinderGeometry(0.05, 0.05, 1, 16).rotateZ(Math.PI / 2),
      new T.MeshStandardMaterial({ color: '#6b3a1f', roughness: 0.6 }),
    );
    r.add(rod);
    for (const side of [-1, 1]) {
      const cap = new T.Mesh(
        new T.SphereGeometry(0.07, 12, 8),
        new T.MeshStandardMaterial({ color: '#d9b45a', metalness: 0.5, roughness: 0.4 }),
      );
      cap.userData.side = side;
      r.add(cap);
    }
    r.userData.rod = rod;
    roll.add(r);
    return r;
  };
  const rollTop = roller();
  const rollBottom = roller();
  for (const m of [paper, rollTop.userData.rod]) {
    m.userData.place = 'engineering'; // clicking the rolled-up scroll opens it too
    targets.push(m);
  }
  // Lays the scroll out for how open it is (t) and how wide it is on this screen
  const shapeScroll = () => {
    const o = ease(Math.min(1, Math.max(0, scroll.t)));
    const out = Math.min(1, o / 0.4); // first it comes out of the niche...
    const open = Math.max(0, (o - 0.4) / 0.6); // ...then it unrolls
    const y = lerp(NICHE.y - 0.32, 1.55, out);
    roll.position.set(0, y, lerp(-0.2, 0.9, out));
    roll.scale.setScalar(lerp(0.62, 1, out));
    const h = Math.max(0.001, scroll.h * open);
    paper.scale.set(scroll.w, h, 1);
    rollTop.position.y = h / 2 + 0.05;
    rollBottom.position.y = -h / 2 - 0.05;
    for (const r of [rollTop, rollBottom]) {
      r.userData.rod.scale.x = scroll.w + 0.1;
      for (const c of r.children)
        if (c.userData.side) c.position.x = (c.userData.side * (scroll.w + 0.16)) / 2;
    }
    roll.updateMatrixWorld(true);
  };
  requestAnimationFrame(() => {
    // (once everything below is set up)
    shapeScroll();
    shapeJournal();
    libLayout(true);
  });
  // where you stand to read it (it fills most of the screen)
  const scrollPose = () => {
    const phone = innerWidth <= 760;
    const at = (x, y, z) => new T.Vector3(x, y, z).applyMatrix4(scrollG.matrixWorld);
    return { pos: at(0, 1.55, phone ? 2.85 : 2.75), look: at(0, 1.55, 0.9) };
  };
  // ---- Pages inside the 3D world: the scroll and the computer ----------------------------
  // When the scroll is open or you sit at the computer, a real page (in an iframe) is laid
  // exactly over the paper or the screen. The scroll only ever shows the engineering page; the
  // computer shows the whole site, from the home page. Each is made the first time and kept,
  // so it remembers where you were.
  const reader = $('reader');
  const READERS = {
    scroll: {
      src: 'engineering.html',
      only: true, // its links to other pages don't go anywhere
      width: [1000, 390], // the page is drawn this wide (computer, phone), then fitted
      // the site's menu and speaker button hidden; the page's own section menu sits at the top
      css: '.top, .sound { display: none !important } .subnav { top: 10px !important }',
      mesh: paper,
      ready: () => state === 'scroll' && scroll.t > 0.97,
    },
    desk: {
      src: 'home.html',
      width: [1280, 390],
      css: '.sound { display: none !important }',
      mesh: deskMesh,
      ready: () => state === 'computer' && Math.abs(monitor.rotation.z - monitorWant) < 0.01,
    },
  };
  let reading = null; // the one open
  const openReader = (r) => {
    reading = r;
    for (const x of Object.values(READERS)) if (x.frame) x.frame.hidden = x !== r;
    if (r.frame) return;
    const f = (r.frame = document.createElement('iframe'));
    f.title = r.src;
    f.src = r.src;
    f.addEventListener('load', () => {
      try {
        const doc = f.contentDocument;
        const home = new URL(r.src, document.baseURI).pathname; // (from the site root)
        // the scroll: always back to its page
        if (r.only && f.contentWindow.location.pathname !== home) return (f.src = r.src);
        const st = doc.createElement('style');
        st.textContent = r.css;
        if (r === READERS.desk) fullSite.href = f.contentWindow.location.href; // its page, full size
        doc.head.appendChild(st);
        if (r.only)
          doc.addEventListener(
            'click',
            (e) => {
              const a = e.target.closest('a[href]');
              if (!a || a.target === '_blank') return;
              const u = new URL(a.href, f.contentWindow.location.href);
              if (u.origin === location.origin && u.pathname !== home) e.preventDefault();
            },
            true,
          );
      } catch (e) {} // (not allowed when the page is opened straight from the folder)
    });
    reader.appendChild(f);
  };
  function openScroll() {
    closePanels();
    current = null;
    hallZ = hallGoal = clampHall(engPlace.z + 0.3);
    facing = facingGoal = 0;
    scroll.w = innerWidth <= 760 ? 1.3 : 1.9;
    scroll.want = 1;
    leave.hidden = false;
    document.body.classList.add('reading');
    openReader(READERS.scroll);
    goTo(scrollPose(), 'scroll', 1.6);
  }
  // Sitting at the computer: lean in until the screen fills most of yours
  const deskPose = () => ({
    pos: deskScreen.clone().add(new T.Vector3(0, 0, innerWidth <= 760 ? -1.05 : -0.56)),
    look: deskScreen.clone(),
  });
  function openDesk() {
    closePanels();
    current = null;
    leave.hidden = false;
    document.body.classList.add('reading');
    monitorWant = innerWidth <= 760 ? Math.PI / 2 : 0;
    document.body.classList.add('at-computer');
    openReader(READERS.desk);
    goTo(deskPose(), 'computer', 1.4);
  }
  // Keeps the page laid exactly over the paper or screen (it faces you square on, so a flat
  // rectangle fits), drawn at the page's width and shrunk to fit
  const corner = new T.Vector3();
  const placeReader = () => {
    const show = !!reading && reading.ready();
    reader.classList.toggle('on', show);
    if (!show) return;
    let [x0, y0, x1, y1] = [Infinity, Infinity, -Infinity, -Infinity];
    for (const [x, y] of [
      [-0.5, 0.5],
      [0.5, 0.5],
      [-0.5, -0.5],
      [0.5, -0.5],
    ]) {
      const { width: gw, height: gh } = reading.mesh.geometry.parameters; // its real size
      corner
        .set(x * gw, y * gh, 0)
        .applyMatrix4(reading.mesh.matrixWorld)
        .project(camera);
      const sx = ((corner.x + 1) / 2) * innerWidth;
      const sy = ((1 - corner.y) / 2) * innerHeight;
      [x0, y0, x1, y1] = [Math.min(x0, sx), Math.min(y0, sy), Math.max(x1, sx), Math.max(y1, sy)];
    }
    const w = x1 - x0;
    const h = y1 - y0;
    Object.assign(reader.style, {
      left: `${x0}px`,
      top: `${y0}px`,
      width: `${w}px`,
      height: `${h}px`,
    });
    const k = Math.min(1, w / reading.width[innerWidth <= 760 ? 1 : 0]);
    Object.assign(reading.frame.style, {
      width: `${w / k}px`,
      height: `${h / k}px`,
      transform: `scale(${k})`,
    });
  };

  // ---- On phones ------------------------------------------------------------------------
  // A button for what's in front of you (so you don't have to hit small things), a button to
  // turn around, and a card the first time that shows how to move. Not used with a mouse.
  if (touch) document.body.classList.add('touch');
  const goBtn = $('go');
  const howto = $('howto');
  let goNow = null; // what the button does right now
  const goTo3 = (at, label, go) => ({ at, label, go });
  const hallGo = [
    ...places.map((p) =>
      goTo3(
        p.center,
        p.door
          ? p.secret
            ? 'Through the unmarked door'
            : `Enter ${p.name}`
          : p.key === 'library'
            ? 'Open the library chest'
            : p.key === 'engineering'
              ? 'Read the engineering scroll'
              : p.key === 'journal'
                ? 'Read the journal'
                : `Open ${p.name}`,
        () => choose(p.key),
      ),
    ),
    goTo3(deskScreen, 'Use the computer', () => openDesk()),
  ];
  const doorGo = targets
    .filter((t) => t.userData.corridor)
    .map((t) =>
      goTo3(t.getWorldPosition(new T.Vector3()), `Enter ${t.userData.corridor.name}`, () =>
        enterCorridor(t.userData.corridor),
      ),
    );
  const pieceGo = (k) => goTo3(k.center, `Look at “${k.title || 'Untitled'}”`, () => openPiece(k));
  const ahead = new T.Vector3();
  const towards = new T.Vector3();
  const pickGo = () => {
    let list = [];
    if (state === 'hall') list = hallGo;
    else if (state === 'corridor') {
      list = [...doorGo, ...cur.pieces.map(pieceGo)];
      if (cur === studio) list.push(goTo3(studio.window, 'Look through the window', toStudio));
    } else if (state === 'square') list = sq.pieces.map(pieceGo);
    camera.getWorldDirection(ahead).setY(0).normalize();
    const far = state === 'square' ? 7 : 4.5;
    const wide = state === 'square' ? 0.9 : 0.35; // how close to straight ahead it must be
    let best = null;
    let bestScore = Infinity;
    for (const o of list) {
      towards.subVectors(o.at, camera.position).setY(0);
      const dist = towards.length();
      if (dist > far || dist < 0.3) continue;
      const cos = towards.dot(ahead) / dist;
      if (cos < wide) continue;
      const score = dist * (2 - cos);
      if (score < bestScore) [best, bestScore] = [o, score];
    }
    return best;
  };
  goBtn.addEventListener('click', () => goNow && goNow.go());
  // ▲ ▼: press and hold to walk
  let holdDir = 0;
  for (const [id, d] of [
    ['walk-on', 1],
    ['walk-back', -1],
  ]) {
    const btn = $(id);
    btn.addEventListener('pointerdown', (e) => {
      e.preventDefault();
      holdDir = d;
      hint.classList.add('gone');
    });
    for (const type of ['pointerup', 'pointerleave', 'pointercancel'])
      btn.addEventListener(type, () => (holdDir = 0));
    btn.addEventListener('contextmenu', (e) => e.preventDefault());
  }
  $('turn').addEventListener('click', () => {
    if (state === 'square') sq.yawGoal += Math.PI;
    else if (state === 'hall' || state === 'corridor') facingGoal = facingGoal > 1.5 ? 0 : Math.PI;
  });
  const showHowto = () => {
    howto.hidden = false;
    $('howto-ok').focus({ preventScroll: true });
  };
  $('help').addEventListener('click', showHowto);
  $('howto-ok').addEventListener('click', () => {
    howto.hidden = true;
    try {
      localStorage.setItem('archivist-howto', '1');
    } catch (e) {}
  });
  // On a phone the button is called "More", like the photos' one
  if (touch) $('piece-beyond').textContent = 'More';
  // "Beyond the canvas" (called "More" on a phone): the same pop-out as the Paintings page, with the
  // details, journal posts and behind-the-scenes photos (app.js). Its arrows step through
  // the paintings in this gallery.
  $('piece-beyond').addEventListener('click', () => {
    const list = current.holder.pieces
      .map((x) => (window.PAINTINGS || []).find((p) => p.id === x.id))
      .filter(Boolean);
    if (window.openPainting) openPainting(current.id, list);
  });
  $('piece-more').addEventListener('click', () => {
    const more = card.classList.toggle('more');
    $('piece-more').textContent = more ? 'Less' : 'More';
    $('piece-more').setAttribute('aria-expanded', String(more));
  });
  // the list of places moves into the map panel, so the bar at the bottom stays short
  if (touch) {
    $('map').prepend(foundNav);
    $('map-toggle').textContent = 'Places';
  }

  // ---- Paintings: loaded when you get near ---------------------------------------------
  // A small copy for the wall (drawn into a canvas, so it takes little memory), the full
  // image only while you're standing in front of it.
  let warned = false;
  function loadLow(k) {
    if (k.low || k.loading) return;
    if (fromFolder) {
      if (!warned) say('Open this page with Live Server to see the paintings', 5000);
      warned = true;
      return;
    }
    k.loading = true;
    const img = new Image();
    img.decoding = 'async';
    img.onload = () => {
      k.loading = false;
      const s = Math.min(1, SETTINGS.wallImage / Math.max(img.width, img.height));
      const c = document.createElement('canvas');
      c.width = Math.round(img.width * s);
      c.height = Math.round(img.height * s);
      c.getContext('2d').drawImage(img, 0, 0, c.width, c.height);
      const t = new T.CanvasTexture(c);
      t.colorSpace = T.SRGBColorSpace;
      t.anisotropy = 8;
      k.low = t;
      k.ratio = img.width / img.height;
      setShape(k, k.ratio);
      if (!k.full) show(k, t);
    };
    img.onerror = () => (k.loading = false);
    img.src = `${k.folder}${k.image}`;
  }
  function loadFull(k) {
    if (fromFolder || k.full) return;
    loader.load(`${k.folder}${k.image}`, (t) => {
      if (current !== k) return t.dispose(); // you've already moved on
      t.colorSpace = T.SRGBColorSpace;
      t.anisotropy = 8;
      k.full = t;
      show(k, t);
    });
  }
  function dropFull(k) {
    if (!k.full) return;
    k.full.dispose();
    k.full = null;
    if (k.low) show(k, k.low);
  }
  function unload(k) {
    dropFull(k);
    if (k.low) k.low.dispose();
    k.low = null;
    k.pic.material.map = null;
    k.pic.material.color.set('#3a2a2a');
    k.pic.material.needsUpdate = true;
  }
  function show(k, t) {
    k.pic.material.map = t;
    k.pic.material.color.set('#f2ede8');
    k.pic.material.needsUpdate = true;
  }
  // Every so often: show only the corridors near you, and load or let go of paintings
  const segDist = (pnt, a, b) => {
    const ab = tmp2.subVectors(b, a);
    const t = Math.max(0, Math.min(1, tmp3.subVectors(pnt, a).dot(ab) / ab.lengthSq()));
    return pnt.distanceTo(tmp3.copy(a).addScaledVector(ab, t));
  };
  const tmp2 = new T.Vector3();
  const tmp3 = new T.Vector3();
  const tidy = () => {
    const eye = camera.position;
    for (const c of holders) {
      c.group.visible = state !== 'painting' && segDist(eye, c.start, c.end) < 40;
      for (const k of c.pieces) {
        const d = eye.distanceTo(k.center);
        if (c.group.visible && d < SETTINGS.nearPainting) loadLow(k);
        else if (d > SETTINGS.farPainting && (k.low || k.full)) unload(k);
      }
    }
    junction.visible = exhibit.group.visible;
  };

  // ---- The map ---------------------------------------------------------------------------
  // Drawn from the same layout: each area appears once you've been inside it.
  const areas = [];
  const area = (name, a, b, w, secret) => {
    const r = {
      name,
      x0: Math.min(a.x, b.x),
      x1: Math.max(a.x, b.x),
      z0: Math.min(a.z, b.z),
      z1: Math.max(a.z, b.z),
      seen: false,
      secret,
    };
    // widen the strip sideways to the corridor's width
    if (r.x1 - r.x0 < r.z1 - r.z0) {
      r.x0 -= w / 2;
      r.x1 += w / 2;
    } else {
      r.z0 -= w / 2;
      r.z1 += w / 2;
    }
    areas.push(r);
    return r;
  };
  const hallArea = area('The hall', new T.Vector3(MID, 0, NEAR), new T.Vector3(MID, 0, FAR), W);
  hallArea.seen = true;
  for (const c of corridors) c.area = area(c.name, c.start, c.end, c.width, c === studio);
  area(SQUARE.title, sq.start, sq.end, SQUARE.size);
  {
    const a = new T.Vector3(-JUNCTION.width / 2, 0, 0).applyMatrix4(junction.matrixWorld);
    const b = new T.Vector3(JUNCTION.width / 2, 0, -JUNCTION.depth).applyMatrix4(
      junction.matrixWorld,
    );
    areas.push({
      name: 'Painting exhibits',
      x0: Math.min(a.x, b.x),
      x1: Math.max(a.x, b.x),
      z0: Math.min(a.z, b.z),
      z1: Math.max(a.z, b.z),
      seen: false,
    });
  }
  const bounds = areas.reduce(
    (m, r) => ({
      x0: Math.min(m.x0, r.x0),
      x1: Math.max(m.x1, r.x1),
      z0: Math.min(m.z0, r.z0),
      z1: Math.max(m.z1, r.z1),
    }),
    { x0: Infinity, x1: -Infinity, z0: Infinity, z1: -Infinity },
  );
  const drawMap = () => {
    const c = mapCanvas.getContext('2d');
    const w = mapCanvas.width;
    const h = mapCanvas.height;
    c.clearRect(0, 0, w, h);
    const pad = 14;
    const s = Math.min(
      (w - 2 * pad) / (bounds.x1 - bounds.x0),
      (h - 2 * pad) / (bounds.z1 - bounds.z0),
    );
    const X = (x) => pad + (x - bounds.x0) * s;
    const Y = (z) => pad + (z - bounds.z0) * s;
    for (const r of areas) {
      if (!r.seen) continue;
      c.fillStyle = r.secret ? 'rgba(244,143,177,0.75)' : 'rgba(255,236,220,0.55)';
      c.fillRect(X(r.x0), Y(r.z0), (r.x1 - r.x0) * s, (r.z1 - r.z0) * s);
    }
    for (const p of counted) {
      if (!p.found) continue;
      c.fillStyle = '#f2b134';
      c.beginPath();
      c.arc(X(p.center.x), Y(p.center.z), 3, 0, 7);
      c.fill();
    }
    c.fillStyle = '#d7261e';
    c.beginPath();
    c.arc(X(camera.position.x), Y(camera.position.z), 4.5, 0, 7);
    c.fill();
  };
  $('map-toggle').addEventListener('click', () => {
    mapBox.hidden = !mapBox.hidden;
    $('map-toggle').setAttribute('aria-expanded', String(!mapBox.hidden));
    if (!mapBox.hidden) drawMap();
  });

  // ---- Stepping into the painting ------------------------------------------------------
  // The painting's lens mapped onto the screen, so the 3D view lines up with the picture
  let startLens = { ...PAINTING };
  const fitLens = () => {
    const r = introImg.getBoundingClientRect();
    if (!r.width) return;
    const k = (PAINTING.r - PAINTING.l) / r.width; // tangent per pixel
    startLens = {
      l: PAINTING.l - r.left * k,
      r: PAINTING.r + (innerWidth - r.right) * k,
      t: PAINTING.t + r.top * k,
      b: PAINTING.b - (innerHeight - r.bottom) * k,
    };
  };
  const endLens = () => {
    const t = Math.tan((innerWidth / innerHeight < 0.8 ? 38 : 30) * (Math.PI / 180));
    const a = innerWidth / innerHeight;
    return { l: -t * a, r: t * a, t, b: -t };
  };
  function enter() {
    if (state !== 'painting') return;
    fitLens();
    state = 'entering';
    enterT = reduce ? 1 : 0;
    intro.classList.add('going');
    setTimeout(() => (intro.hidden = true), reduce ? 0 : 900);
  }
  $('enter').addEventListener('click', enter);
  introImg.addEventListener('click', enter);
  // Back from the studio: skip the opening and stand by the unmarked doorway
  if (arriving === 'studio') {
    intro.hidden = true;
    enterT = 1;
    state = 'entering';
    hallZ = hallGoal = clampHall(studioDoor.z + 1.2);
    find(studioDoor);
  }

  const ease = (t) => (t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2);
  const ramp = (t, a, b) => Math.min(1, Math.max(0, (t - a) / (b - a)));
  const lerp = (a, b, t) => a + (b - a) * t;

  // ---- Size and the drawing loop -------------------------------------------------------
  const resize = () => {
    renderer.setSize(innerWidth, innerHeight, false);
    fitLens();
    if (state !== 'painting' && state !== 'entering') {
      const e = endLens();
      setLens(camera, e.l, e.r, e.t, e.b);
    }
  };
  addEventListener('resize', resize);
  resize();
  introImg.addEventListener('load', fitLens);

  const ENTER_SECONDS = 4.2;
  const tmp = new T.Vector3();
  const yawLook = new T.Vector3();
  const dirA = new T.Vector3();
  const dirB = new T.Vector3();
  const up = new T.Vector3(0, 1, 0);
  let yaw = 0;
  let last = performance.now();
  let tidyAt = 0;
  let lidOpen = 0;
  let goAt = 0;
  const frame = (now) => {
    const dt = Math.min(0.1, (now - last) / 1000);
    last = now;

    if (state === 'painting' || state === 'entering') {
      if (state === 'entering') enterT = Math.min(1, enterT + dt / ENTER_SECONDS);
      const e = ease(enterT);
      // the lens straightens out and you walk from the painter's spot to the middle of the hall
      const end = endLens();
      const lens = ['l', 'r', 't', 'b'].map((k) =>
        lerp(startLens[k], end[k], ease(ramp(enterT, 0.15, 0.9))),
      );
      setLens(camera, ...lens);
      camera.position.set(lerp(0, MID, e), HALL.eye, lerp(0, START_Z, e));
      camera.lookAt(camera.position.x, HALL.eye - 0.05 * e, camera.position.z - 4);
      // the painting fades from the walls, the lights go down and the lantern comes up
      paintMat.uniforms.opacity.value = 1 - ramp(enterT, 0.45, 0.92);
      hemi.intensity = lerp(2.2, 0.06, ramp(enterT, 0.45, 1));
      lanternWant = lanternPower = lerp(0, SETTINGS.lantern, ramp(enterT, 0.6, 1));
      if (enterT >= 1) {
        for (const m of paintedHall) m.visible = false;
        state = 'hall';
        hallPose(view);
        showHint('hall');
        document.body.classList.add('inside');
        let seen = false;
        try {
          seen = localStorage.getItem('archivist-howto');
        } catch (e) {}
        if (touch && !seen) showHowto();
        if (arriving !== 'studio') {
          subtitle.classList.add('show');
          setTimeout(() => subtitle.classList.remove('show'), 7000);
        }
      }
    } else {
      // walking eases toward where you're heading
      hallZ += (hallGoal - hallZ) * Math.min(1, dt * 4);
      along += (alongGoal - along) * Math.min(1, dt * 4);
      facing += (facingGoal - facing) * Math.min(1, dt * 2.2);
      if (state === 'hall') hallPose(view);
      if (state === 'corridor') corridorPose(cur, along, view);
      if (state === 'square') {
        sq.pos.lerp(sq.goal, Math.min(1, dt * 3));
        sq.yaw += (sq.yawGoal - sq.yaw) * Math.min(1, dt * 8);
        sq.pitch += (sq.pitchGoal - sq.pitch) * Math.min(1, dt * 8);
        sqPose(view);
      }
      if (state === 'moving') {
        tween = Math.min(1, tween + dt / tweenTime);
        const t = ease(tween);
        view.pos.lerpVectors(from.pos, to.pos, t);
        // turn smoothly from one way of looking to the other (not through the middle of the
        // room, which made the camera dip when going between paintings on opposite walls)
        dirA.subVectors(from.look, from.pos);
        dirB.subVectors(to.look, to.pos);
        const la = dirA.length();
        const lb = dirB.length();
        const ya = Math.atan2(dirA.x, dirA.z);
        let dy = Math.atan2(dirB.x, dirB.z) - ya;
        dy -= Math.round(dy / (2 * Math.PI)) * 2 * Math.PI;
        const yw = ya + dy * t;
        const pt = lerp(Math.asin(dirA.y / la), Math.asin(dirB.y / lb), t);
        view.look
          .set(Math.sin(yw) * Math.cos(pt), Math.sin(pt), Math.cos(yw) * Math.cos(pt))
          .multiplyScalar(lerp(la, lb, t))
          .add(view.pos);
        if (tween >= 1) arrive();
      }
      camera.position.copy(view.pos);
      // a little look toward the pointer while walking (more in the branching room)
      const inRooms = state === 'corridor' && cur === exhibit && along > exhibit.length - 0.6;
      const free = state === 'hall' || state === 'corridor';
      const turn = !free ? 0 : touch ? touchLook : -pointer.x * (inRooms ? 0.8 : 0.35);
      yaw += (turn - yaw) * Math.min(1, dt * 3);
      yawLook.subVectors(view.look, view.pos).applyAxisAngle(up, yaw).add(view.pos);
      camera.lookAt(yawLook);
      roomsNav.hidden = !inRooms;
      if (inRooms && !hint.classList.contains('gone') && hint.textContent !== hints.rooms)
        showHint('rooms');
      // light: the galleries' soft light follows you; the lantern dims when you step up close
      const inGallery = cur && cur !== studio && state !== 'hall' && state !== 'niche';
      roomLight.position.copy(camera.position).setY(3.1);
      // ...tinted by a photo set's string lights
      const tint = (cur && cur.lights) || '#ffd2a8';
      if (tint !== roomLight.userData.tint) roomLight.color.set((roomLight.userData.tint = tint));
      const roomWant = inGallery ? (state === 'piece' ? 1.2 : SETTINGS.galleryLight) : 0;
      roomLight.intensity += (roomWant - roomLight.intensity) * Math.min(1, dt * 2);
      lanternWant = state === 'piece' ? SETTINGS.lanternUpClose : SETTINGS.lantern;
      lanternPower += (lanternWant - lanternPower) * Math.min(1, dt * 3);
    }
    // holding ▲ or ▼ (phones)
    if (holdDir && state === 'square') walkSquare(holdDir * dt * 3);
    else if (holdDir && (state === 'hall' || state === 'corridor')) walk(holdDir * dt * 5.5);
    // the monitor turns upright (on a phone) or back
    if (Math.abs(monitorWant - monitor.rotation.z) > 0.001)
      monitor.rotation.z += (monitorWant - monitor.rotation.z) * Math.min(1, dt * 4);
    else monitor.rotation.z = monitorWant;
    // the scroll comes out and unrolls (or rolls back up)
    if (Math.abs(scroll.want - scroll.t) > 0.001) {
      scroll.t += (scroll.want - scroll.t) * Math.min(1, dt * (scroll.want ? 2.2 : 3));
      shapeScroll();
    }
    // the chest's lid
    lidOpen += (lidWant - lidOpen) * Math.min(1, dt * 3);
    lid.rotation.x = -1.9 * ease(Math.min(1, lidOpen));
    chestGlow.material.opacity = 0.55 * lidOpen;
    // the library room: books fly between the stacks and the middle
    if (libRoom.visible) {
      for (const m of libBooks) {
        const tw = m.userData.tw;
        if (!tw) continue;
        tw.t = Math.min(1, tw.t + dt / (reduce ? 0.01 : 0.75));
        const e = ease(tw.t);
        m.position.lerpVectors(tw.p0, tw.p1, e);
        m.position.y += Math.sin(Math.PI * e) * tw.arc;
        m.quaternion.slerpQuaternions(tw.q0, tw.q1, e);
        m.scale.setScalar(lerp(tw.s0, tw.s1, e));
        if (tw.t >= 1) m.userData.tw = null;
      }
      // the one in the middle turns gently, so you see it's a book
      const mid = libBooks[lib.at];
      if (mid && !mid.userData.tw && !reduce) mid.rotation.y = Math.sin(now * 0.0008) * 0.18;
    }
    // the journal comes off the shelf and opens (or closes and goes back)
    if (Math.abs(journal.want - journal.t) > 0.001) {
      journal.t += (journal.want - journal.t) * Math.min(1, dt * 2.2);
      shapeJournal();
    }
    // ...and a page turns
    if (journal.flip) {
      const f = journal.flip;
      f.t = Math.min(1, f.t + dt / (reduce ? 0.01 : 0.7));
      const e = ease(f.t);
      flipper.rotation.y = f.n > 0 ? -Math.PI * e : -Math.PI * (1 - e);
      if (f.t >= 1) {
        showSpread();
        flipper.visible = false;
        journal.flip = null;
      }
    }
    flame.material.opacity = Math.min(0.8, lanternPower / 20);
    camera.updateMatrixWorld();

    // the lantern goes where the pointer points (or ahead, before you've moved it)
    if (state !== 'painting') {
      if (state === 'computer') {
        lanternGoal.copy(deskScreen).add(new T.Vector3(0.6, 0.5, -0.8));
      } else if (state === 'scroll' || scroll.want) {
        lanternGoal.copy(scrollPose().pos).add(new T.Vector3(0, 0.7, 0));
      } else if (state === 'books' || libRoom.visible) {
        // over your shoulder, lighting the books
        lanternGoal.copy(camera.position).add(new T.Vector3(0.5, 0.6, -1.2));
      } else if (state === 'journal' || journal.want) {
        lanternGoal
          .copy(journalPose().pos)
          .add(new T.Vector3(0, 0.8, 0))
          .lerp(jbook.getWorldPosition(tmp), 0.4);
      } else if (current && current.out) {
        lanternGoal.copy(current.center).addScaledVector(current.out, 0.9);
      } else if (current && current.normal) {
        // stepped up to a painting: the lantern hangs back, above your shoulder
        lanternGoal.copy(current.center).addScaledVector(current.normal, 1.8).setY(2.4);
      } else {
        ray.setFromCamera(pointerSeen ? pointer : new T.Vector2(0.35, 0.05), camera);
        if (state === 'hall') {
          const onPlace = ray.intersectObjects(targets.filter((t) => t.userData.place))[0];
          if (onPlace && onPlace.distance < 10)
            find(places.find((x) => x.key === onPlace.object.userData.place));
        }
        const hit = ray.intersectObjects(surfaces.filter((s) => isShown(s)))[0];
        if (hit && hit.distance < 12) {
          const nrm = hit.face.normal.clone().transformDirection(hit.object.matrixWorld);
          lanternGoal.copy(hit.point).addScaledVector(nrm, 0.75);
          lanternGoal.y = Math.min(HALL.height - 0.4, Math.max(0.3, lanternGoal.y));
        }
      }
      lantern.position.lerp(lanternGoal, Math.min(1, dt * 6));
      flame.position.copy(lantern.position);
      // a gentle flicker
      const flicker = reduce ? 1 : 0.95 + 0.05 * Math.sin(now * 0.013) * Math.sin(now * 0.0071);
      lantern.intensity = lanternPower * flicker;
    }

    // places: found when your light reaches them; found ones glow
    if (state !== 'painting' && state !== 'entering') {
      for (const p of places) {
        const near = tmp.copy(lantern.position).distanceTo(p.center) < 2;
        if (!p.found && state === 'hall' && near) find(p);
        p.light += ((p.found ? 1 : 0) - p.light) * Math.min(1, dt * 2);
        if (p.back) p.back.color.setScalar(0.17 + 0.83 * p.light);
        p.glow.material.opacity = 0.42 * p.light;
      }
      endNote.classList.toggle('show', state === 'hall' && hallZ < END_Z + 3);
      // the map: mark where you've been
      const e = camera.position;
      for (const r of areas)
        if (!r.seen && e.x > r.x0 - 0.3 && e.x < r.x1 + 0.3 && e.z > r.z0 - 0.3 && e.z < r.z1 + 0.3)
          r.seen = true;
    }
    if (touch && now > goAt) {
      goAt = now + 200;
      goNow = ['hall', 'corridor', 'square'].includes(state) ? pickGo() : null;
      document.body.classList.toggle('up-close', !card.hidden); // a card on screen
      goBtn.hidden = !goNow;
      if (goNow && goBtn.textContent !== goNow.label) goBtn.textContent = goNow.label;
    }
    if (now > tidyAt) {
      tidyAt = now + 400;
      tidy();
      if (!mapBox.hidden) drawMap();
    }

    renderer.render(scene, camera);
    placeReader();
    requestAnimationFrame(frame);
  };
  requestAnimationFrame(frame);
})();
