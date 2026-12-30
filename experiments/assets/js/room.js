/*
 * room.js - the 3D studio (room.html), a PROTOTYPE.
 *
 * A small model of my home office, built from simple shapes with three.js. Clicking an object
 * (or its button at the bottom) glides the camera to it and opens a panel with the work that
 * goes with it. How it's organised:
 *   SPOTS    one entry per clickable object: its name, the camera view, and the panel
 *   build*   one function per piece of furniture; sizes are in metres
 *   the rest the scene, lights, picking (what's under the pointer), camera moves and panels
 * The panels read the same data files as the rest of the site (data.js, photos-data.js,
 * journal-data.js, library-data.js), so new work shows up here by itself.
 */
(() => {
  const canvas = document.getElementById('room');
  if (!window.THREE || !canvas.getContext('webgl2')) {
    document.getElementById('no3d').hidden = false;
    return;
  }
  const T = THREE;
  const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;

  // ---- What each object opens ----------------------------------------------------------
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
  const pick = (ids) =>
    ids.map((id) => (window.PAINTINGS || []).find((p) => p.id === id)).filter(Boolean);

  // What's pinned to the pegboard behind the desk, left to right, top row then bottom row.
  // `file` is the image's name in assets/img/journal/ (a drawing) or assets/img/photography/
  // (a photo). Each also needs a small copy in assets/js/room-art.js (ROOM_PINS).
  const PINS = [
    { kind: 'drawing', file: 'ig116-1.jpg' },
    { kind: 'photo', file: '2026-03_Respiration_HIGHLIGHT.jpg' },
    { kind: 'drawing', file: 'ig129-1.jpg' },
    { kind: 'photo', file: 'm010-1.jpg' },
    { kind: 'drawing', file: 'ig107-1.jpg' },
    { kind: 'photo', file: '2026-05_silly-goose-mosh_double_HIGHLIGHT.jpg' },
    { kind: 'drawing', file: 'ig091-1.jpg' },
    { kind: 'photo', file: '2026-03_Candle_HIGHLIGHT.jpg' },
    { kind: 'photo', file: 'm021-1.jpg' },
    { kind: 'drawing', file: 'ig085-1.jpg' },
    { kind: 'photo', file: 'm035-1.jpg' },
    { kind: 'drawing', file: 'ig104-1.jpg' },
    { kind: 'photo', file: '2026-06_Bialetti.jpg' },
    { kind: 'drawing', file: 'ig113-1.jpg' },
    { kind: 'photo', file: '2026-03_night-skating.jpg' },
    { kind: 'drawing', file: 'ig117-1.jpg' },
  ];

  const SPOTS = {
    easel: {
      name: 'The easel',
      what: 'Paintings',
      view: { pos: [-0.55, 1.35, 0.35], look: [-1.45, 1.15, -1.2] },
      html: () =>
        panel(
          'The easel',
          'Paintings',
          'Painting from life: light, colour, and the people and places around me.',
          thumbs(
            pick([
              'shikoku-no-omoide',
              'syanne',
              'sara-in-raphaels-studio',
              'larakin',
              'au-relais-paris',
              'darkness-surrounding',
            ]).map((p) => ({
              href: `paintings.html#p=${p.id}`,
              src: `assets/img/paintings/${p.image}`,
              alt: p.title,
            })),
          ),
          'paintings.html',
          'All the paintings →',
        ),
    },
    camera: {
      name: 'The camera',
      what: 'Photography',
      view: { pos: [0.25, 1.4, 1.2], look: [1.15, 1.15, -0.1] },
      html: () =>
        panel(
          'The camera',
          'Photography',
          'Film and digital: the city, my friends, and light doing interesting things.',
          thumbs(
            latest(window.PHOTOS)
              .slice(0, 6)
              .map((p) => ({
                href: 'photography.html',
                src: `assets/img/photography/${p.image}`,
                alt: p.title,
              })),
          ),
          'photography.html',
          'All the photographs →',
        ),
    },
    notebook: {
      name: 'The sketchbook',
      what: 'Journal',
      view: { pos: [0.55, 1.45, -0.55], look: [0.6, 0.78, -1.45] },
      html: () =>
        panel(
          'The sketchbook',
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
    },
    pegboard: {
      name: 'The pegboard',
      what: 'Pegboard',
      view: { pos: [0.6, 1.2, -0.5], look: [0.6, 1.17, -1.77] },
      html: () => {
        const drawings = PINS.filter((p) => p.kind === 'drawing').map((p) => {
          const e = (window.JOURNAL || []).find((j) => j.images[0] === p.file);
          return {
            href: e && window.entryUrl ? window.entryUrl(e) : 'journal.html',
            src: `assets/img/journal/${p.file}`,
            alt: e ? e.title : 'A drawing',
          };
        });
        const photos = PINS.filter((p) => p.kind === 'photo').map((p) => {
          const ph = (window.PHOTOS || []).find((x) => x.image === p.file);
          return {
            href: 'photography.html',
            src: `assets/img/photography/${p.file}`,
            alt: ph ? ph.title : 'A photograph',
          };
        });
        return panel(
          'The pegboard',
          'Drawings and photographs',
          'What is pinned up over the desk right now: drawings from the sketchbooks and life drawing, and photographs on film and digital.',
          `<h3 class="sub">Drawings</h3>${thumbs(drawings)}` +
            `<h3 class="sub">Photographs</h3>${thumbs(photos)}` +
            `<a class="btn ghost" href="journal.html">Open the journal →</a>`,
          'photography.html',
          'All the photographs →',
        );
      },
    },
    nook: {
      name: 'The reading nook',
      what: 'Library',
      view: { pos: [0.45, 1.6, -0.35], look: [-1.75, 0.95, 0.95] },
      html: () =>
        panel(
          'The reading nook',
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
    },
    robot: {
      name: 'The robot arm',
      what: 'Engineering',
      view: { pos: [-0.35, 1.5, -0.55], look: [-0.95, 1.1, -1.6] },
      html: () =>
        panel(
          'The robot arm',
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
    },
    guitars: {
      name: 'The guitars',
      what: 'Wander',
      view: { pos: [0.3, 1.25, 2.3], look: [1.45, 0.75, 0.9] },
      html: () =>
        panel(
          'The guitars',
          'Wander',
          'Put the music on and wander through everything: paintings, photos and the journal, all mixed together.',
          '',
          'wander.html',
          'Feel free to wander →',
        ),
    },
    window: {
      name: 'The window',
      what: 'Places',
      view: { pos: [0.4, 1.6, 0.2], look: [2.2, 1.55, -0.6] },
      html: () =>
        panel(
          'The window',
          'A life spread across continents',
          'Six places that made me.',
          `<ul class="places-list">${[
            ['Cartagena', 'where I was born'],
            ['Miami', 'where I grew up'],
            ['Atlanta', 'home base, for now'],
            ['Tokyo', 'where I lived and worked'],
            ['Paris', 'a second lens'],
            ['Milano', 'family roots'],
          ]
            .map(([c, t]) => `<li><b>${c}</b> · ${t}</li>`)
            .join('')}</ul>`,
          'experiments/places.html',
          'See them on the map →',
        ),
    },
    hat: {
      name: 'The sombrero vueltiao',
      what: 'The journey',
      view: { pos: [-1.0, 1.85, 0.4], look: [-2.2, 1.9, -0.5] },
      html: () =>
        panel(
          'The sombrero vueltiao',
          'Begin at the beginning',
          'What does it mean to be human? Seven questions, one work each.',
          '',
          'index.html',
          'Take the journey →',
        ),
    },
    plants: {
      name: 'The plants',
      what: 'About me',
      view: { pos: [1.0, 1.4, -0.35], look: [1.85, 1.0, -1.45] },
      html: () =>
        panel(
          'The plants',
          'About me',
          'Artist, engineer and lifelong student, working towards a more human future.',
          '',
          'home.html',
          'Meet Dani →',
        ),
    },
  };
  // Where the camera waits; tall phone screens stand further back so the whole room fits
  const HOME_WIDE = { pos: [0.9, 1.75, 4.4], look: [-0.15, 1.05, -0.6] };
  const HOME_TALL = { pos: [0.0, 2.1, 8.6], look: [-0.05, 1.0, -0.5] };
  let HOME = innerWidth / innerHeight < 0.8 ? HOME_TALL : HOME_WIDE;

  // ---- Scene, camera, renderer --------------------------------------------------------
  const renderer = new T.WebGLRenderer({ canvas, antialias: true });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 1.75));
  renderer.outputColorSpace = T.SRGBColorSpace;
  renderer.toneMapping = T.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.15;
  const scene = new T.Scene();
  scene.background = new T.Color('#1a0a18');
  const camera = new T.PerspectiveCamera(50, 1, 0.05, 50);
  camera.position.set(...HOME.pos);
  const look = new T.Vector3(...HOME.look);

  // ---- Small helpers for building furniture ----------------------------------------------
  const mat = (color, o = {}) =>
    new T.MeshStandardMaterial({ color, roughness: 0.75, metalness: 0, ...o });
  const M = {
    wall: mat('#d9c9d0', { roughness: 0.95 }),
    floor: mat('#8f8088', { roughness: 1 }),
    white: mat('#f2eef0'),
    wood: mat('#9a6440', { roughness: 0.6 }),
    oak: mat('#b88452', { roughness: 0.6 }),
    black: mat('#1d1a20', { roughness: 0.5 }),
    steel: mat('#b9bcc4', { metalness: 0.7, roughness: 0.3 }),
    gold: mat('#d8b050', { metalness: 0.8, roughness: 0.3 }),
    yellow: mat('#f2b705', { roughness: 0.45 }),
    leaf: mat('#3f8a4c', { roughness: 0.7, side: T.DoubleSide }),
    clay: mat('#f4f1ee'),
    glass: new T.MeshPhysicalMaterial({
      color: '#e8f0ff',
      roughness: 0.05,
      transmission: 0.9,
      transparent: true,
      opacity: 0.35,
    }),
  };
  const box = (w, h, d, m, x = 0, y = 0, z = 0, parent = scene) => {
    const mesh = new T.Mesh(new T.BoxGeometry(w, h, d), m);
    mesh.position.set(x, y, z);
    parent.add(mesh);
    return mesh;
  };
  const cyl = (rt, rb, h, m, x = 0, y = 0, z = 0, parent = scene, seg = 20) => {
    const mesh = new T.Mesh(new T.CylinderGeometry(rt, rb, h, seg), m);
    mesh.position.set(x, y, z);
    parent.add(mesh);
    return mesh;
  };
  const group = (x = 0, y = 0, z = 0, ry = 0) => {
    const g = new T.Group();
    g.position.set(x, y, z);
    g.rotation.y = ry;
    scene.add(g);
    return g;
  };
  const canvasTexture = (w, h, draw) => {
    const c = document.createElement('canvas');
    c.width = w;
    c.height = h;
    draw(c.getContext('2d'), w, h);
    const t = new T.CanvasTexture(c);
    t.colorSpace = T.SRGBColorSpace;
    return t;
  };
  const loader = new T.TextureLoader();
  const art = (id) => {
    const a = (window.ROOM_ART || {})[id];
    if (!a) return { map: null, ratio: 1 };
    const t = loader.load(a.src);
    t.colorSpace = T.SRGBColorSpace;
    return { map: t, ratio: a.w / a.h };
  };
  // A box with soft, rounded edges (r = how round), for cushions, the amp and the drawers
  const rbox = (w, h, d, r, m, x = 0, y = 0, z = 0, parent = scene) => {
    const sh = new T.Shape();
    const a = w / 2 - r;
    const b = h / 2 - r;
    sh.moveTo(-a, -h / 2);
    sh.lineTo(a, -h / 2);
    sh.quadraticCurveTo(w / 2, -h / 2, w / 2, -b);
    sh.lineTo(w / 2, b);
    sh.quadraticCurveTo(w / 2, h / 2, a, h / 2);
    sh.lineTo(-a, h / 2);
    sh.quadraticCurveTo(-w / 2, h / 2, -w / 2, b);
    sh.lineTo(-w / 2, -b);
    sh.quadraticCurveTo(-w / 2, -h / 2, -a, -h / 2);
    const geo = new T.ExtrudeGeometry(sh, {
      depth: Math.max(0.001, d - 2 * r),
      bevelEnabled: true,
      bevelSize: r,
      bevelThickness: r,
      bevelSegments: 3,
      curveSegments: 6,
    });
    geo.translate(0, 0, -(d - 2 * r) / 2);
    const mesh = new T.Mesh(geo, m);
    mesh.position.set(x, y, z);
    parent.add(mesh);
    return mesh;
  };
  // A soft dot of light: drawn on top, adding light, so lamps seem to glow
  const dot = canvasTexture(64, 64, (c) => {
    const g = c.createRadialGradient(32, 32, 0, 32, 32, 32);
    g.addColorStop(0, 'rgba(255,255,255,1)');
    g.addColorStop(0.25, 'rgba(255,255,255,0.45)');
    g.addColorStop(1, 'rgba(255,255,255,0)');
    c.fillStyle = g;
    c.fillRect(0, 0, 64, 64);
  });
  const glowAt = (color, size, x, y, z, strength = 0.6) => {
    const sp = new T.Sprite(
      new T.SpriteMaterial({
        map: dot,
        color,
        transparent: true,
        opacity: strength,
        blending: T.AdditiveBlending,
        depthWrite: false,
      }),
    );
    sp.position.set(x, y, z);
    sp.scale.setScalar(size);
    scene.add(sp);
    return sp;
  };
  // A soft shadow on the floor under furniture
  const shade0 = canvasTexture(64, 64, (c) => {
    const g = c.createRadialGradient(32, 32, 0, 32, 32, 32);
    g.addColorStop(0, 'rgba(20,0,20,0.55)');
    g.addColorStop(1, 'rgba(20,0,20,0)');
    c.fillStyle = g;
    c.fillRect(0, 0, 64, 64);
  });
  const shadowAt = (x, z, w, d) => {
    const m = new T.Mesh(
      new T.PlaneGeometry(w, d),
      new T.MeshBasicMaterial({ map: shade0, transparent: true, depthWrite: false }),
    );
    m.rotation.x = -Math.PI / 2;
    m.position.set(x, 0.004, z);
    scene.add(m);
  };

  // A pinned drawing or photo's small copy (ROOM_PINS in room-art.js)
  const pin = (file) => {
    const a = (window.ROOM_PINS || {})[file];
    if (!a) return null;
    const t = loader.load(a.src);
    t.colorSpace = T.SRGBColorSpace;
    return { map: t, ratio: a.w / a.h };
  };
  // A painting on a stretched canvas, `h` metres tall
  const painting = (id, h, x, y, z, ry = 0, parent = scene) => {
    const { map, ratio } = art(id);
    const g = new T.Group();
    g.position.set(x, y, z);
    g.rotation.y = ry;
    parent.add(g);
    box(h * ratio, h, 0.03, M.white, 0, 0, 0, g);
    const face = new T.Mesh(
      new T.PlaneGeometry(h * ratio, h),
      new T.MeshStandardMaterial({ map, roughness: 0.6 }),
    );
    face.position.z = 0.016;
    g.add(face);
    return g;
  };

  // ---- The room -------------------------------------------------------------------------
  const W = 4.4; // width (x)
  const D = 3.8; // depth (z)
  const H = 2.7; // height
  const carpet = canvasTexture(256, 256, (c, w, h) => {
    c.fillStyle = '#8f8088';
    c.fillRect(0, 0, w, h);
    for (let i = 0; i < 9000; i++) {
      c.fillStyle = Math.random() < 0.5 ? 'rgba(255,230,245,0.10)' : 'rgba(40,10,40,0.10)';
      c.fillRect(Math.random() * w, Math.random() * h, 1.5, 1.5);
    }
  });
  carpet.wrapS = carpet.wrapT = T.RepeatWrapping;
  carpet.repeat.set(6, 5);
  box(W, 0.02, D, mat('#ffffff', { map: carpet, roughness: 1 }), 0, -0.01, 0);
  for (const [w, d, x, z] of [
    [W, 0.02, 0, -D / 2 + 0.015],
    [0.02, D, -W / 2 + 0.015, 0],
    [0.02, D, W / 2 - 0.015, 0],
  ])
    box(w, 0.09, d, M.white, x, 0.045, z); // skirting boards
  // the blue light bar standing in the back corner
  cyl(
    0.025,
    0.025,
    1.5,
    mat('#9fb8ff', { emissive: '#3d6bff', emissiveIntensity: 2.2 }),
    -2.08,
    0.78,
    -1.78,
    scene,
    10,
  );
  glowAt('#3d6bff', 1.1, -2.05, 1.0, -1.7, 0.55);
  glowAt('#3d6bff', 0.9, -2.05, 0.4, -1.7, 0.4);
  box(W, H, 0.02, M.wall, 0, H / 2, -D / 2); // back wall
  box(0.02, H, D, M.wall, -W / 2, H / 2, 0); // left wall
  box(0.02, H, D, M.wall, W / 2, H / 2, 0); // right wall (with the window)
  box(W, 0.02, D, mat('#cbb8c2'), 0, H, 0); // ceiling
  const rug = cyl(0.75, 0.75, 0.01, mat('#c9506b', { roughness: 1 }), -1.15, 0.006, 1.05);
  rug.scale.z = 0.8;

  // ---- The easel, its painting and the paint table (Paintings) ---------------------------
  const easel = group(-1.45, 0, -1.15, 0.5);
  for (const [x, rz] of [
    [-0.32, -0.06],
    [0.32, 0.06],
  ]) {
    const leg = box(0.05, 1.95, 0.05, M.oak, x, 0.97, 0, easel);
    leg.rotation.z = rz;
  }
  const back = box(0.05, 1.8, 0.05, M.oak, 0, 0.9, -0.38, easel);
  back.rotation.x = -0.2;
  box(0.62, 0.05, 0.12, M.oak, 0, 0.82, 0.03, easel); // the ledge
  box(0.08, 0.08, 0.08, M.oak, 0, 1.68, 0.02, easel); // the top clamp
  painting('shikoku-no-omoide', 0.6, 0, 1.15, 0.05, 0, easel).rotation.x = -0.08;
  const table = group(-0.95, 0, -0.7, 0.35);
  box(0.6, 0.03, 0.42, M.white, 0, 0.72, 0, table);
  box(0.05, 0.72, 0.05, M.white, 0, 0.36, 0, table);
  box(0.4, 0.02, 0.3, M.white, 0, 0.01, 0, table);
  const tray = box(0.5, 0.03, 0.34, M.white, 0, 0.75, 0, table);
  const paint = canvasTexture(256, 180, (c, w, h) => {
    c.fillStyle = '#f2eef0';
    c.fillRect(0, 0, w, h);
    const cols = [
      '#d7261e',
      '#2346d8',
      '#f2b705',
      '#ef6f67',
      '#7c3aed',
      '#1d1a20',
      '#3f8a4c',
      '#ffffff',
    ];
    for (let i = 0; i < 70; i++) {
      c.fillStyle = cols[i % cols.length];
      c.globalAlpha = 0.75;
      c.beginPath();
      c.ellipse(
        20 + Math.random() * 216,
        20 + Math.random() * 140,
        6 + Math.random() * 22,
        4 + Math.random() * 12,
        Math.random() * 3,
        0,
        7,
      );
      c.fill();
    }
  });
  const smear = new T.Mesh(
    new T.PlaneGeometry(0.46, 0.3),
    new T.MeshStandardMaterial({ map: paint, roughness: 0.4 }),
  );
  smear.rotation.x = -Math.PI / 2;
  smear.position.set(0, 0.767, 0);
  table.add(smear);
  for (let i = 0; i < 4; i++) {
    const b = cyl(
      0.006,
      0.006,
      0.26,
      i % 2 ? M.oak : M.black,
      -0.12 + i * 0.05,
      0.775,
      0.12,
      table,
      6,
    );
    b.rotation.z = Math.PI / 2;
  }

  // ---- The white shelf, the red mushroom lamp and the robot arm (Engineering) -------------
  const cube = group(-0.85, 0, -1.68);
  // rounded white panels, a divider in the middle and a back
  for (const y of [0.95, 0.5, 0.08]) rbox(0.92, 0.03, 0.38, 0.01, M.white, 0, y, 0, cube);
  for (const x of [-0.445, 0.445]) rbox(0.03, 0.9, 0.38, 0.01, M.white, x, 0.51, 0, cube);
  box(0.02, 0.42, 0.36, M.white, 0, 0.29, 0, cube);
  box(0.88, 0.88, 0.01, mat('#ece6ee'), 0, 0.5, -0.185, cube);
  for (const x of [-0.4, 0.4]) cyl(0.015, 0.015, 0.07, M.black, x, 0.035, 0.15, cube, 8); // feet
  // a few things on the lower shelves: engineering books and a coil of red wire
  for (let i = 0; i < 6; i++)
    box(
      0.035,
      0.27 + (i % 3) * 0.03,
      0.22,
      mat(['#1d1a20', '#2346d8', '#f4f1ee'][i % 3]),
      -0.38 + i * 0.04,
      0.24 + (i % 3) * 0.015,
      0,
      cube,
    );
  const coil = new T.Mesh(new T.TorusGeometry(0.06, 0.012, 8, 24), mat('#d7261e'));
  coil.rotation.x = Math.PI / 2;
  coil.position.set(0.2, 0.53, 0.05);
  cube.add(coil);
  box(0.3, 0.22, 0.26, mat('#e9e4f2', { transparent: true, opacity: 0.7 }), -0.2, 0.63, 0, cube);
  box(0.26, 0.18, 0.26, mat('#e9e4f2', { transparent: true, opacity: 0.7 }), 0.18, 0.2, 0, cube);
  const lamp = group(-0.48, 0.97, -1.66);
  cyl(0.03, 0.05, 0.12, M.white, 0, 0.06, 0, lamp);
  const cap = new T.Mesh(
    new T.SphereGeometry(0.12, 24, 12, 0, Math.PI * 2, 0, Math.PI / 2),
    mat('#ff3b3b', { emissive: '#ff2020', emissiveIntensity: 0.8 }),
  );
  cap.position.y = 0.11;
  lamp.add(cap);
  // the Kartell lamp: a glowing pink cube
  box(
    0.16,
    0.16,
    0.16,
    mat('#ff4fa0', {
      emissive: '#ff2b8a',
      emissiveIntensity: 1.2,
      transparent: true,
      opacity: 0.9,
    }),
    -1.12,
    1.05,
    -1.66,
  );

  const robot = group(-0.95, 0.97, -1.62, 0.6);
  cyl(0.07, 0.08, 0.05, M.black, 0, 0.025, 0, robot);
  cyl(0.05, 0.05, 0.12, M.yellow, 0, 0.1, 0, robot);
  const shoulder = new T.Group();
  shoulder.position.y = 0.16;
  robot.add(shoulder);
  cyl(0.035, 0.035, 0.09, M.black, 0, 0, 0, shoulder).rotation.z = Math.PI / 2;
  const upper = box(0.06, 0.26, 0.06, M.yellow, 0, 0.12, 0, shoulder);
  shoulder.rotation.z = 0.35;
  const elbow = new T.Group();
  elbow.position.y = 0.25;
  shoulder.add(elbow);
  cyl(0.03, 0.03, 0.08, M.black, 0, 0, 0, elbow).rotation.z = Math.PI / 2;
  box(0.05, 0.2, 0.05, M.yellow, 0, 0.1, 0, elbow);
  elbow.rotation.z = -1.25;
  const wrist = new T.Group();
  wrist.position.y = 0.2;
  elbow.add(wrist);
  cyl(0.025, 0.025, 0.05, M.black, 0, 0.02, 0, wrist);
  box(0.06, 0.02, 0.02, M.steel, 0, 0.05, 0, wrist);
  void upper;

  // ---- Paintings on the walls -----------------------------------------------------------
  painting('sara-in-raphaels-studio', 0.62, -1.5, 2.0, -1.88);
  painting('altar-ego', 0.62, -0.72, 1.62, -1.88);
  painting('larakin', 0.58, 2.18, 1.65, 1.15, -Math.PI / 2);
  painting('ransack-reality', 0.5, -2.18, 2.2, 0.75, Math.PI / 2);

  // ---- Wall shelves, pegboard and the desk (Journal) --------------------------------------
  const shelves = group(0.85, 0, -1.78);
  // two black rails on the wall with brackets holding three white boards
  for (const x of [-0.5, 0.5]) {
    box(0.025, 0.95, 0.012, M.black, x, 1.9, -0.105, shelves);
    for (const y of [1.55, 1.9, 2.25]) {
      box(0.012, 0.012, 0.2, M.black, x, y - 0.022, 0.0, shelves);
      const brace = box(0.01, 0.012, 0.14, M.black, x, y - 0.07, -0.04, shelves);
      brace.rotation.x = 0.7;
    }
  }
  for (const y of [1.55, 1.9, 2.25]) rbox(1.4, 0.026, 0.24, 0.008, M.white, 0, y, 0.02, shelves);
  // top shelf: a row of manga, a bookend, a little plant (added with the plants below)
  const spine = [
    '#e03b3b',
    '#f2b705',
    '#2a9d8f',
    '#3a6ff7',
    '#ef6f67',
    '#8e44ad',
    '#f4a261',
    '#1d1a20',
  ];
  for (let i = 0; i < 20; i++) {
    const hgt = 0.16 + (i % 4 === 1 ? 0.02 : 0);
    box(
      0.022,
      hgt,
      0.15,
      mat(spine[i % spine.length]),
      0.12 + i * 0.024,
      2.263 + hgt / 2,
      0.02,
      shelves,
    );
  }
  const leaning = box(0.024, 0.17, 0.15, mat('#2346d8'), 0.62, 2.34, 0.02, shelves);
  leaning.rotation.z = -0.3;
  box(0.012, 0.12, 0.12, M.black, 0.1, 2.32, 0.02, shelves); // bookend
  // a small vase with dried stems
  cyl(0.035, 0.05, 0.14, mat('#e9dcc9', { roughness: 0.5 }), -0.5, 2.33, 0.03, shelves, 16);
  for (let i = 0; i < 4; i++) {
    const st = cyl(
      0.003,
      0.003,
      0.22,
      mat('#c49a6c'),
      -0.5 + (i - 1.5) * 0.015,
      2.48,
      0.03,
      shelves,
      4,
    );
    st.rotation.z = (i - 1.5) * 0.18;
  }
  // middle shelf: the speaker, a framed photo and records leaning on each other
  rbox(0.2, 0.12, 0.12, 0.015, M.black, 0.25, 1.975, 0.02, shelves);
  cyl(0.035, 0.035, 0.005, M.steel, 0.25, 1.975, 0.083, shelves, 16).rotation.x = Math.PI / 2;
  // records leaning on each other; the front one is the Ransack Reality album cover
  for (let i = 0; i < 3; i++) {
    const rec = box(
      0.28,
      0.28,
      0.008,
      mat(['#1d1a20', '#d7261e', '#f4f1ee'][i]),
      -0.42 + i * 0.02,
      2.055,
      -0.05 + i * 0.012,
      shelves,
    );
    rec.rotation.x = -0.06 - i * 0.03;
  }
  const cover = painting('ransack-reality', 0.28, -0.36, 2.055, -0.005, 0, shelves);
  cover.rotation.x = -0.16;
  const framed = new T.Group();
  framed.position.set(-0.05, 1.99, 0.0);
  framed.rotation.set(-0.12, 0.15, 0);
  shelves.add(framed);
  box(0.13, 0.17, 0.012, M.black, 0, 0, 0, framed);
  const fp = pin('m010-1.jpg');
  if (fp) {
    const ph = new T.Mesh(
      new T.PlaneGeometry(0.1, 0.14),
      new T.MeshStandardMaterial({ map: fp.map }),
    );
    ph.position.z = 0.007;
    framed.add(ph);
  }
  // bottom shelf: notebooks stacked, the glowing purple cube, a candle
  for (let i = 0; i < 5; i++)
    rbox(
      0.3 - (i % 2) * 0.02,
      0.034,
      0.22,
      0.006,
      mat(['#c7b8ff', '#ffd1e8', '#bfe3ff', '#fff1b8', '#d6f5d6'][i]),
      -0.25,
      1.581 + i * 0.036,
      0.02,
      shelves,
    ).rotation.y = (i - 2) * 0.05;
  box(
    0.16,
    0.16,
    0.16,
    mat('#8f7bff', {
      emissive: '#6d4bff',
      emissiveIntensity: 1.4,
      transparent: true,
      opacity: 0.85,
    }),
    0.4,
    1.645,
    0.02,
    shelves,
  );
  cyl(0.03, 0.03, 0.06, mat('#f4ece0'), 0.12, 1.593, 0.03, shelves, 16);
  cyl(
    0.004,
    0.004,
    0.02,
    mat('#ffd28a', { emissive: '#ffb347', emissiveIntensity: 2 }),
    0.12,
    1.633,
    0.03,
    shelves,
    6,
  );

  // The pegboard behind the desk, with drawings and photographs pinned to it (clickable)
  const pegboard = group(0.6, 1.17, -1.765);
  const pegTex = canvasTexture(1024, 576, (c, w, h) => {
    c.fillStyle = '#f6f3f5';
    c.fillRect(0, 0, w, h);
    c.fillStyle = '#cfc8d2';
    for (let x = 16; x < w; x += 32)
      for (let y = 16; y < h; y += 32) {
        c.beginPath();
        c.arc(x, y, 4, 0, 7);
        c.fill();
      }
  });
  rbox(
    1.1,
    0.62,
    0.018,
    0.006,
    new T.MeshStandardMaterial({ color: '#ffffff' }),
    0,
    0,
    0,
    pegboard,
  );
  const pegFace = new T.Mesh(
    new T.PlaneGeometry(1.09, 0.61),
    new T.MeshStandardMaterial({ map: pegTex, roughness: 0.8 }),
  );
  pegFace.position.z = 0.0095;
  pegboard.add(pegFace);
  // a ruler hanging along the right edge
  box(0.02, 0.32, 0.004, mat('#d8b050', { metalness: 0.3 }), 0.5, 0.0, 0.03, pegboard);
  // the pins: 8 across, 2 rows; each slightly crooked, with a coloured push pin
  const pinCols = ['#d7261e', '#2346d8', '#f2b705', '#3f8a4c'];
  let rs = 3;
  const wob = () => ((rs = (rs * 9301 + 49297) % 233280) / 233280 - 0.5) * 2;
  PINS.forEach((p, i) => {
    const t = pin(p.file);
    if (!t) return;
    const col = i % 8;
    const row = Math.floor(i / 8);
    const size = 0.13;
    const w = t.ratio >= 1 ? size : size * t.ratio;
    const h = t.ratio >= 1 ? size / t.ratio : size;
    const g = new T.Group();
    g.position.set(
      -0.47 + col * 0.125 + wob() * 0.008,
      0.13 - row * 0.27 + wob() * 0.02,
      0.012 + i * 0.0004,
    );
    g.rotation.z = wob() * 0.07;
    pegboard.add(g);
    if (p.kind === 'photo') {
      // a white border, like a print
      const border = new T.Mesh(new T.PlaneGeometry(w + 0.012, h + 0.012), M.white);
      g.add(border);
    }
    // a little of its own light, so the colours read true under the studio's pink lights
    const img = new T.Mesh(
      new T.PlaneGeometry(w, h),
      new T.MeshStandardMaterial({
        map: t.map,
        emissiveMap: t.map,
        emissive: '#ffffff',
        emissiveIntensity: 0.45,
        roughness: 0.7,
      }),
    );
    img.position.z = 0.0008;
    g.add(img);
    const head = new T.Mesh(
      new T.SphereGeometry(0.008, 10, 8),
      mat(pinCols[i % 4], { roughness: 0.35 }),
    );
    head.position.set(0, h / 2 - 0.006, 0.008);
    g.add(head);
  });

  const desk = group(0.85, 0, -1.55);
  box(1.6, 0.04, 0.66, M.wood, 0, 0.75, 0, desk);
  box(0.42, 0.72, 0.6, M.black, -0.55, 0.36, 0, desk);
  for (const y of [0.18, 0.42, 0.62]) box(0.36, 0.005, 0.005, M.steel, -0.55, y, 0.301, desk);
  for (const [x, z] of [
    [0.76, -0.3],
    [0.76, 0.3],
  ])
    box(0.03, 0.73, 0.03, M.black, x, 0.365, z, desk);
  painting('maria-victoria', 0.38, 0.45, 0.97, -0.22, 0, desk).rotation.x = -0.12;
  // the desk lamp: a black arm with a glowing bar
  const dl = group(1.45, 0.77, -1.7);
  cyl(0.05, 0.06, 0.02, M.black, 0, 0.01, 0, dl);
  const arm = box(0.015, 0.55, 0.015, M.black, 0, 0.28, 0, dl);
  void arm;
  const bar = box(
    0.3,
    0.02,
    0.04,
    mat('#ffffff', { emissive: '#ffe8c8', emissiveIntensity: 1.5 }),
    -0.1,
    0.56,
    0.1,
    dl,
  );
  void bar;

  // the open sketchbook
  const notebook = group(0.55, 0.77, -1.42, 0.15);
  const pageTex = canvasTexture(256, 160, (c, w, h) => {
    c.fillStyle = '#fbf8f2';
    c.fillRect(0, 0, w, h);
    c.strokeStyle = '#2346d8';
    c.lineWidth = 2;
    c.beginPath();
    c.arc(70, 70, 34, 0.3, 5.6);
    c.moveTo(42, 120);
    c.quadraticCurveTo(70, 90, 100, 122);
    c.stroke();
    c.strokeStyle = '#9b93a0';
    c.lineWidth = 1;
    for (let y = 30; y < 150; y += 14) {
      c.beginPath();
      c.moveTo(150, y);
      c.lineTo(240, y);
      c.stroke();
    }
    c.fillStyle = '#d7261e';
    c.fillRect(126, 0, 3, h);
  });
  box(0.44, 0.012, 0.29, M.black, 0, 0.006, 0, notebook);
  const pages = new T.Mesh(
    new T.PlaneGeometry(0.42, 0.27),
    new T.MeshStandardMaterial({ map: pageTex }),
  );
  pages.rotation.x = -Math.PI / 2;
  pages.position.y = 0.014;
  notebook.add(pages);
  const pen = cyl(0.006, 0.006, 0.16, M.black, 0.26, 0.012, 0.04, notebook, 8);
  pen.rotation.set(Math.PI / 2, 0, 0.6);

  // the clear folding chair
  const chair = group(0.95, 0, -0.85, 0.3);
  box(0.42, 0.02, 0.4, M.glass, 0, 0.46, 0, chair);
  box(0.42, 0.36, 0.02, M.glass, 0, 0.7, -0.22, chair);
  for (const x of [-0.2, 0.2]) {
    box(0.02, 0.9, 0.02, M.steel, x, 0.45, 0.05, chair).rotation.x = 0.25;
    box(0.02, 0.9, 0.02, M.steel, x, 0.45, -0.05, chair).rotation.x = -0.25;
  }

  // ---- The window and the city at night (Places) -----------------------------------------
  const city = canvasTexture(512, 360, (c, w, h) => {
    const sky = c.createLinearGradient(0, 0, 0, h);
    sky.addColorStop(0, '#120a2e');
    sky.addColorStop(0.6, '#4a1a5e');
    sky.addColorStop(1, '#a0305e');
    c.fillStyle = sky;
    c.fillRect(0, 0, w, h);
    const towers = [
      [20, 150, 60],
      [90, 80, 50],
      [150, 190, 70],
      [235, 40, 55],
      [300, 120, 80],
      [390, 70, 45],
      [445, 160, 60],
    ];
    for (const [x, top, tw] of towers) {
      c.fillStyle = '#0d0716';
      c.fillRect(x, top, tw, h - top);
      for (let y = top + 12; y < h - 10; y += 22)
        for (let wx = x + 8; wx < x + tw - 8; wx += 16)
          if (Math.random() < 0.4) {
            c.fillStyle = Math.random() < 0.8 ? '#ffd98a' : '#8fd3ff';
            c.fillRect(wx, y, 7, 9);
          }
    }
    c.fillStyle = '#e8f4ff'; // the bright tower
    c.fillRect(258, 40, 6, h);
    c.fillStyle = '#ff3b3b';
    c.fillRect(255, 30, 12, 6);
  });
  const win = group(2.19, 0, -0.6, -Math.PI / 2);
  const view = new T.Mesh(new T.PlaneGeometry(2.2, 1.55), new T.MeshBasicMaterial({ map: city }));
  view.position.y = 1.6;
  win.add(view);
  for (const x of [-1.1, -0.37, 0.37, 1.1]) box(0.05, 1.6, 0.06, M.white, x, 1.6, 0.02, win);
  for (const y of [0.82, 2.38]) box(2.25, 0.05, 0.06, M.white, 0, y, 0.02, win);
  box(2.3, 0.04, 0.2, M.white, 0, 0.8, 0.1, win); // the sill

  // ---- The camera on its tripod (Photography) -------------------------------------------
  const cam = group(1.15, 0, -0.1, -2.2);
  for (let i = 0; i < 3; i++) {
    const a = (i / 3) * Math.PI * 2;
    const leg = cyl(
      0.012,
      0.012,
      1.25,
      M.black,
      Math.sin(a) * 0.16,
      0.6,
      Math.cos(a) * 0.16,
      cam,
      8,
    );
    leg.rotation.set(Math.cos(a) * 0.26, 0, -Math.sin(a) * 0.26);
  }
  cyl(0.03, 0.03, 0.08, M.black, 0, 1.24, 0, cam);
  box(0.2, 0.13, 0.08, M.black, 0, 1.33, 0, cam);
  box(0.06, 0.04, 0.06, M.black, 0.05, 1.41, 0, cam);
  const lens = cyl(0.045, 0.05, 0.11, M.steel, 0, 1.33, 0.09, cam);
  lens.rotation.x = Math.PI / 2;
  const glassL = cyl(
    0.04,
    0.04,
    0.005,
    mat('#2b3a66', { metalness: 0.9, roughness: 0.1 }),
    0,
    1.33,
    0.146,
    cam,
  );
  glassL.rotation.x = Math.PI / 2;

  // ---- The reading nook: a bookshelf, an armchair and a lamp (Library) ---------------------
  const nook = group(-2.02, 0, 0.7, Math.PI / 2);
  for (const y of [0.04, 0.42, 0.8, 1.18, 1.56]) rbox(1.1, 0.03, 0.3, 0.008, M.wood, 0, y, 0, nook);
  rbox(1.18, 0.04, 0.34, 0.012, M.wood, 0, 1.93, 0.01, nook); // the top, a little wider
  for (const x of [-0.56, 0.56]) rbox(0.035, 1.94, 0.31, 0.01, M.wood, x, 0.97, 0, nook);
  box(1.1, 1.94, 0.01, mat('#7d4f33', { roughness: 0.7 }), 0, 0.97, -0.15, nook);
  box(1.1, 0.06, 0.01, M.wood, 0, 0.08, 0.15, nook); // kick board
  // on top: a little plant and a globe
  cyl(0.05, 0.04, 0.09, mat('#f4f1ee'), -0.3, 1.995, 0, nook, 14);
  for (let i = 0; i < 6; i++) {
    const lf = new T.Mesh(new T.SphereGeometry(0.03, 8, 6), M.leaf);
    lf.scale.set(1, 0.35, 0.6);
    lf.position.set(-0.3 + Math.cos(i) * 0.04, 2.06 + (i % 2) * 0.02, Math.sin(i) * 0.04);
    lf.rotation.z = Math.cos(i) * 0.8;
    nook.add(lf);
  }
  cyl(0.02, 0.04, 0.02, M.black, 0.3, 1.96, 0, nook, 12);
  const globe = new T.Mesh(new T.SphereGeometry(0.08, 20, 14), mat('#3a6ff7', { roughness: 0.4 }));
  globe.position.set(0.3, 2.06, 0);
  nook.add(globe);
  const bookCols = [
    '#d7261e',
    '#2346d8',
    '#f2b705',
    '#ef6f67',
    '#1d1a20',
    '#f4f1ee',
    '#3f8a4c',
    '#7c3aed',
    '#c4813a',
  ];
  let seed = 7;
  const rnd = () => (seed = (seed * 9301 + 49297) % 233280) / 233280;
  for (const y of [0.06, 0.44, 0.82, 1.2, 1.58]) {
    let x = -0.52;
    while (x < 0.5) {
      const w = 0.025 + rnd() * 0.03;
      const h = 0.22 + rnd() * 0.1;
      if (rnd() < 0.08) {
        x += 0.06;
        continue;
      }
      box(
        w,
        h,
        0.2,
        mat(bookCols[Math.floor(rnd() * bookCols.length)]),
        x + w / 2,
        y + 0.015 + h / 2,
        0.02,
        nook,
      );
      x += w + 0.004;
    }
  }
  const armchair = group(-1.3, 0, 1.05, 0.75);
  const velvet = mat('#7a2a5a', { roughness: 0.9 });
  rbox(0.8, 0.34, 0.72, 0.06, velvet, 0, 0.21, 0, armchair);
  rbox(0.8, 0.62, 0.2, 0.08, velvet, 0, 0.62, -0.28, armchair);
  for (const x of [-0.36, 0.36]) rbox(0.14, 0.3, 0.72, 0.06, velvet, x, 0.5, 0, armchair);
  rbox(0.54, 0.12, 0.52, 0.05, mat('#943570', { roughness: 0.9 }), 0, 0.43, 0.05, armchair);
  rbox(
    0.3,
    0.26,
    0.1,
    0.05,
    mat('#f2b705', { roughness: 0.9 }),
    0.18,
    0.62,
    -0.14,
    armchair,
  ).rotation.z = 0.2; // a cushion
  for (const [x, z] of [
    [-0.33, -0.3],
    [0.33, -0.3],
    [-0.33, 0.3],
    [0.33, 0.3],
  ])
    cyl(0.02, 0.015, 0.05, M.oak, x, 0.02, z, armchair, 8);
  shadowAt(-1.3, 1.05, 1.3, 1.2);
  // a little stack of books on the floor beside it
  for (let i = 0; i < 4; i++)
    box(
      0.24 - i * 0.02,
      0.045,
      0.17,
      mat(['#2346d8', '#f2b705', '#d7261e', '#f4f1ee'][i]),
      -0.68,
      0.025 + i * 0.046,
      1.55,
    ).rotation.y = i * 0.25;
  const floorLamp = group(-1.85, 0, 1.6);
  cyl(0.12, 0.14, 0.03, M.black, 0, 0.015, 0, floorLamp);
  cyl(0.012, 0.012, 1.5, M.black, 0, 0.76, 0, floorLamp);
  const shade = cyl(
    0.08,
    0.16,
    0.16,
    mat('#fff1d6', { emissive: '#ffcf80', emissiveIntensity: 1.2 }),
    0.08,
    1.5,
    0,
    floorLamp,
  );
  shade.rotation.z = -0.3;
  glowAt('#ffb860', 1.2, -1.75, 1.45, 1.6, 0.55);

  // ---- The sombrero vueltiao on the wall (the journey) ------------------------------------
  const braid = canvasTexture(256, 256, (c, w) => {
    const cx = w / 2;
    for (let r = 128; r > 0; r -= 9) {
      c.fillStyle = Math.floor(r / 9) % 2 ? '#1d1a20' : '#f1e7cf';
      c.beginPath();
      c.arc(cx, cx, r, 0, 7);
      c.fill();
    }
    c.strokeStyle = '#1d1a20';
    c.lineWidth = 2;
    for (let a = 0; a < 6.28; a += 0.2) {
      c.beginPath();
      c.moveTo(cx + Math.cos(a) * 60, cx + Math.sin(a) * 60);
      c.lineTo(cx + Math.cos(a + 0.1) * 70, cx + Math.sin(a + 0.1) * 70);
      c.stroke();
    }
  });
  const hat = group(-2.17, 1.9, -0.55, Math.PI / 2);
  const brim = new T.Mesh(
    new T.CircleGeometry(0.33, 40),
    new T.MeshStandardMaterial({ map: braid, side: T.DoubleSide }),
  );
  hat.add(brim);
  const crown = new T.Mesh(
    new T.SphereGeometry(0.15, 24, 12, 0, Math.PI * 2, 0, Math.PI / 2),
    new T.MeshStandardMaterial({ map: braid }),
  );
  crown.rotation.x = Math.PI / 2;
  hat.add(crown);

  // ---- The plants (About me) ----------------------------------------------------------------
  const plants = new T.Group();
  scene.add(plants);
  // a monstera leaf: a heart shape with slits cut into its sides
  const leafShape = new T.Shape();
  leafShape.moveTo(0, 0);
  leafShape.bezierCurveTo(-0.16, 0.02, -0.2, 0.18, -0.08, 0.27);
  leafShape.lineTo(-0.02, 0.24);
  leafShape.bezierCurveTo(-0.01, 0.27, 0.01, 0.27, 0.02, 0.24);
  leafShape.lineTo(0.08, 0.27);
  leafShape.bezierCurveTo(0.2, 0.18, 0.16, 0.02, 0, 0);
  for (const [sx, sy] of [
    [-0.09, 0.08],
    [-0.11, 0.15],
    [0.09, 0.08],
    [0.11, 0.15],
  ]) {
    const hole = new T.Path();
    hole.moveTo(sx * 0.35, sy);
    hole.lineTo(sx * 1.15, sy + 0.02);
    hole.lineTo(sx * 1.15, sy + 0.035);
    hole.lineTo(sx * 0.35, sy + 0.01);
    leafShape.holes.push(hole);
  }
  const leafGeo = new T.ShapeGeometry(leafShape, 8);
  const leafMats = [
    mat('#3f8a4c', { side: T.DoubleSide }),
    mat('#2f7040', { side: T.DoubleSide }),
    mat('#5aa35e', { side: T.DoubleSide }),
  ];
  const monstera = (x, y, z, s, potColor, parent) => {
    const g = new T.Group();
    g.position.set(x, y, z);
    g.scale.setScalar(s);
    parent.add(g);
    cyl(0.12, 0.09, 0.2, mat(potColor), 0, 0.1, 0, g);
    for (let i = 0; i < 7; i++) {
      const a = (i / 7) * Math.PI * 2 + 0.3;
      const stem = cyl(
        0.006,
        0.006,
        0.35,
        M.leaf,
        Math.cos(a) * 0.06,
        0.35,
        Math.sin(a) * 0.06,
        g,
        6,
      );
      stem.rotation.set(Math.sin(a) * 0.5, 0, -Math.cos(a) * 0.5);
      const leaf = new T.Mesh(leafGeo, leafMats[i % 3]);
      leaf.position.set(Math.cos(a) * 0.14, 0.42 + (i % 3) * 0.07, Math.sin(a) * 0.14);
      leaf.rotation.set(-0.9 - (i % 2) * 0.3, -a + Math.PI / 2, 0, 'YXZ');
      leaf.rotation.order = 'YXZ';
      g.add(leaf);
    }
    return g;
  };
  monstera(-1.12, 0.97, -1.62, 0.55, '#d7261e', plants); // on the white shelf
  monstera(1.88, 0, -1.55, 1.15, '#f4f1ee', plants); // tall one by the window
  shadowAt(1.88, -1.55, 0.5, 0.5);
  monstera(1.35, 2.27, -1.75, 0.4, '#f4f1ee', plants); // on the top shelf

  // ---- The guitars and the amp (Wander) -----------------------------------------------------
  const guitars = group(1.5, 0, 0.95, -0.7);
  const sgShape = new T.Shape();
  sgShape.moveTo(-0.17, -0.22);
  sgShape.quadraticCurveTo(-0.2, 0.05, -0.12, 0.08);
  sgShape.lineTo(-0.16, 0.24); // left horn
  sgShape.quadraticCurveTo(-0.07, 0.16, -0.05, 0.12);
  sgShape.lineTo(0.05, 0.12);
  sgShape.quadraticCurveTo(0.07, 0.16, 0.16, 0.24); // right horn
  sgShape.lineTo(0.12, 0.08);
  sgShape.quadraticCurveTo(0.2, 0.05, 0.17, -0.22);
  sgShape.quadraticCurveTo(0, -0.3, -0.17, -0.22);
  const guitar = (shape, bodyMat, accents, x, z, lean) => {
    const g = new T.Group();
    g.position.set(x, 0.35, z);
    g.rotation.set(-0.25, 0, lean);
    guitars.add(g);
    const body = new T.Mesh(
      new T.ExtrudeGeometry(shape, {
        depth: 0.045,
        bevelEnabled: true,
        bevelSize: 0.008,
        bevelThickness: 0.008,
      }),
      bodyMat,
    );
    g.add(body);
    box(0.05, 0.6, 0.025, M.black, 0, 0.42, 0.04, g); // neck
    box(0.08, 0.15, 0.02, accents.head, 0, 0.78, 0.035, g); // headstock
    for (const y of [-0.02, -0.11]) box(0.08, 0.035, 0.01, accents.pickup, 0, y, 0.055, g);
    for (const [px, py] of [
      [0.09, -0.15],
      [0.11, -0.08],
    ])
      cyl(0.015, 0.015, 0.02, accents.knob, px, py, 0.055, g, 10).rotation.x = Math.PI / 2;
    return g;
  };
  guitar(
    sgShape,
    mat('#b3121b', { roughness: 0.3, metalness: 0.1 }),
    { head: M.black, pickup: M.black, knob: M.gold },
    -0.15,
    0,
    0.12,
  );
  const synShape = new T.Shape();
  synShape.moveTo(-0.14, -0.24);
  synShape.lineTo(-0.2, 0.0);
  synShape.lineTo(-0.1, 0.06);
  synShape.lineTo(-0.2, 0.3); // the long pointy horn
  synShape.lineTo(-0.04, 0.12);
  synShape.lineTo(0.05, 0.12);
  synShape.lineTo(0.12, 0.2);
  synShape.lineTo(0.12, 0.05);
  synShape.lineTo(0.18, -0.12);
  synShape.lineTo(0.06, -0.26);
  synShape.lineTo(-0.14, -0.24);
  const stripes = canvasTexture(128, 128, (c, w, h) => {
    c.fillStyle = '#121014';
    c.fillRect(0, 0, w, h);
    c.strokeStyle = '#d8b050';
    c.lineWidth = 3;
    for (let i = -h; i < w; i += 16) {
      c.beginPath();
      c.moveTo(i, h);
      c.lineTo(i + h, 0);
      c.stroke();
    }
  });
  stripes.wrapS = stripes.wrapT = T.RepeatWrapping;
  stripes.repeat.set(3, 3);
  guitar(
    synShape,
    mat('#ffffff', { map: stripes, roughness: 0.25 }),
    { head: M.black, pickup: M.black, knob: M.gold },
    0.3,
    0.1,
    -0.1,
  );
  // a little stand under each, and the amp
  for (const x of [-0.15, 0.3]) box(0.22, 0.06, 0.25, M.black, x, 0.03, 0.05, guitars);
  const amp = box(0.5, 0.42, 0.26, M.black, -0.7, 0.21, -0.05, guitars);
  void amp;
  box(0.44, 0.26, 0.005, mat('#3a343c', { roughness: 1 }), -0.7, 0.19, 0.083, guitars);
  box(0.4, 0.03, 0.005, M.steel, -0.7, 0.37, 0.083, guitars);

  // ---- Glows, shadows and a little more of the studio -------------------------------------
  glowAt('#ff2a3a', 0.9, -0.48, 1.12, -1.6, 0.7); // the mushroom lamp
  glowAt('#ff2b8a', 0.7, -1.12, 1.05, -1.6, 0.6); // the pink Kartell cube
  glowAt('#6d4bff', 0.8, 1.25, 1.65, -1.72, 0.7); // the purple cube on the shelf
  glowAt('#ffe2b8', 0.7, 1.35, 1.32, -1.62, 0.45); // the desk lamp
  // a purple light strip under the bottom shelf
  box(
    1.3,
    0.012,
    0.012,
    mat('#c9a8ff', { emissive: '#8a5cff', emissiveIntensity: 2.5 }),
    0.85,
    1.535,
    -1.68,
  );
  for (const [x, z, w, d] of [
    [-1.45, -1.1, 0.9, 0.8],
    [-0.95, -0.7, 0.7, 0.6],
    [-0.85, -1.62, 1.1, 0.55],
    [0.85, -1.5, 1.9, 0.9],
    [-1.95, 0.7, 0.55, 1.3],
    [1.5, 0.95, 1.4, 0.9],
    [1.15, -0.1, 0.6, 0.6],
  ])
    shadowAt(x, z, w, d);

  // the keyboard on its stand by the window
  const keys = group(1.88, 0, 0.42, -Math.PI / 2);
  for (const sgn of [-1, 1]) {
    const legA = box(0.03, 0.85, 0.03, M.black, 0, 0.4, 0, keys);
    legA.rotation.x = sgn * 0.55;
  }
  box(0.95, 0.06, 0.28, M.black, 0, 0.78, 0, keys);
  const keyTex = canvasTexture(256, 64, (c, w, h) => {
    c.fillStyle = '#f7f4f6';
    c.fillRect(0, 0, w, h);
    c.fillStyle = '#1d1a20';
    for (let i = 0; i < 36; i++) {
      c.fillRect(i * 7.1, 0, 1, h);
      if ([1, 2, 4, 5, 6].includes(i % 7)) c.fillRect(i * 7.1 - 2.2, 0, 4.4, h * 0.6);
    }
  });
  const keyTop = new T.Mesh(
    new T.PlaneGeometry(0.85, 0.13),
    new T.MeshStandardMaterial({ map: keyTex }),
  );
  keyTop.rotation.x = -Math.PI / 2;
  keyTop.position.set(0, 0.812, 0.06);
  keys.add(keyTop);

  // floating dust in the lamplight
  const dustN = 140;
  const dustPos = new Float32Array(dustN * 3);
  for (let i = 0; i < dustN; i++) {
    dustPos[i * 3] = (Math.random() - 0.5) * W * 0.9;
    dustPos[i * 3 + 1] = Math.random() * H;
    dustPos[i * 3 + 2] = (Math.random() - 0.5) * D * 0.9;
  }
  const dustGeo = new T.BufferGeometry();
  dustGeo.setAttribute('position', new T.BufferAttribute(dustPos, 3));
  const dust = new T.Points(
    dustGeo,
    new T.PointsMaterial({
      map: dot,
      color: '#ffd6ec',
      size: 0.035,
      transparent: true,
      opacity: 0.55,
      blending: T.AdditiveBlending,
      depthWrite: false,
    }),
  );
  scene.add(dust);

  // ---- Lights: night in the studio, red and purple ---------------------------------------
  scene.add(new T.HemisphereLight('#ffc6e6', '#3a1030', 0.9));
  const fill = new T.DirectionalLight('#ffe9f4', 0.7);
  fill.position.set(1, 3, 4);
  scene.add(fill);
  const red = new T.PointLight('#ff2a3a', 5, 4, 1.4);
  red.position.set(-0.6, 1.25, -1.45);
  scene.add(red);
  const purple = new T.PointLight('#6b3bff', 4, 3.5, 1.4);
  purple.position.set(1.3, 1.8, -1.5);
  scene.add(purple);
  const warm = new T.PointLight('#ffb070', 3, 3, 1.5);
  warm.position.set(-1.75, 1.55, 1.5);
  scene.add(warm);
  const city2 = new T.PointLight('#8fb8ff', 2, 3.5, 1.5);
  city2.position.set(1.9, 1.6, -0.5);
  scene.add(city2);

  // ---- Little Danis around the studio --------------------------------------------------------
  // Pixel sprites from assets/js/room-sprites.js (4 frames each, made in the Sprite Lab). They
  // always face the camera. `frames` is the order the 4 frames play in, one step per `step`
  // seconds. Clicking a Dani opens the object he's busy with.
  // ALL_AT_ONCE = true shows every Dani at once, like the mural photo; false shows one at a
  // time, moving to the next activity every SWITCH_EVERY seconds.
  const ALL_AT_ONCE = true;
  const SWITCH_EVERY = 12;
  const DANIS = [
    {
      sheet: 'painter',
      spot: 'easel',
      at: [-1.08, 0, -1.25],
      frames: '0101010121010103',
      step: 0.45,
    },
    {
      sheet: 'reader',
      spot: 'nook',
      at: [-1.18, 0.4, 1.2],
      frames: '0000100000002000',
      step: 0.5,
    },
    {
      sheet: 'guitarist',
      spot: 'guitars',
      at: [0.55, 0, 0.55],
      frames: '0101010101210103',
      step: 0.3,
    },
    {
      sheet: 'desk',
      spot: 'notebook',
      at: [0.92, 0.32, -0.95],
      frames: '0102010201020103',
      step: 0.4,
    },
    {
      sheet: 'photographer',
      spot: 'camera',
      at: [1.55, 0, -0.45],
      frames: '0000000200100000',
      step: 0.4,
    },
  ];
  const DANI_HEIGHT = 0.85; // metres; the sprite is 28 x 42 pixels
  const danis = [];
  for (const d of DANIS) {
    const src = (window.ROOM_SPRITES || {})[d.sheet];
    if (!src) continue;
    const tex = loader.load(src);
    tex.colorSpace = T.SRGBColorSpace;
    tex.magFilter = T.NearestFilter; // keep the pixels crisp
    tex.minFilter = T.NearestFilter;
    tex.repeat.set(1 / 4, 1);
    const sp = new T.Sprite(new T.SpriteMaterial({ map: tex, color: '#f3e6ee' }));
    sp.scale.set((DANI_HEIGHT * 28) / 42, DANI_HEIGHT, 1);
    sp.position.set(d.at[0], d.at[1] + DANI_HEIGHT / 2, d.at[2]);
    sp.userData.spot = d.spot;
    scene.add(sp);
    danis.push({ ...d, sp, tex });
  }
  // called every frame from the drawing loop
  const animateDanis = (s) => {
    const showing = ALL_AT_ONCE ? -1 : Math.floor(s / SWITCH_EVERY) % danis.length;
    danis.forEach((d, i) => {
      // while a panel is open, only the Dani busy with that object stays, unless he's
      // standing right in front of the camera
      const away =
        current && (d.spot !== current || camera.position.distanceTo(d.sp.position) < 1.4);
      d.sp.visible = (showing < 0 || showing === i) && !away;
      const f = d.frames[Math.floor(s / d.step + i * 3) % d.frames.length];
      d.tex.offset.x = Number(f) / 4;
    });
  };

  // ---- Which objects can be clicked ----------------------------------------------------------
  const clickable = [
    [easel, 'easel'],
    [table, 'easel'],
    [cam, 'camera'],
    [notebook, 'notebook'],
    [pegboard, 'pegboard'],
    [nook, 'nook'],
    [armchair, 'nook'],
    [floorLamp, 'nook'],
    [robot, 'robot'],
    [guitars, 'guitars'],
    [win, 'window'],
    [hat, 'hat'],
    [plants, 'plants'],
  ];
  const targets = [];
  const parts = {}; // spot -> its meshes, for the hover glow
  for (const [obj, spot] of clickable) {
    obj.traverse((m) => {
      if (!m.isMesh) return;
      m.material = m.material.clone(); // so the glow lights only this object
      m.userData.spot = spot;
      (parts[spot] = parts[spot] || []).push(m);
      targets.push(m);
    });
  }
  for (const d of danis) targets.push(d.sp); // the little Danis can be clicked too
  const glow = (spot, on) => {
    for (const m of parts[spot] || []) {
      if (!m.material.emissive) continue;
      if (on) {
        m.userData.e = m.userData.e || [m.material.emissive.clone(), m.material.emissiveIntensity];
        m.material.emissive.set('#ff5c8a');
        m.material.emissiveIntensity = 0.35;
      } else if (m.userData.e) {
        m.material.emissive.copy(m.userData.e[0]);
        m.material.emissiveIntensity = m.userData.e[1];
      }
    }
  };

  // ---- The buttons at the bottom ---------------------------------------------------------
  const objects = document.getElementById('objects');
  objects.innerHTML = Object.entries(SPOTS)
    .map(([k, s]) => `<button type="button" data-spot="${k}">${s.what}</button>`)
    .join('');
  objects.addEventListener('click', (e) => {
    const b = e.target.closest('[data-spot]');
    if (b) open(b.dataset.spot);
  });

  // ---- Moving the camera -------------------------------------------------------------------
  let move = null; // { from, to, t0 }
  const goTo = (v) => {
    move = {
      fromPos: camera.position.clone(),
      fromLook: look.clone(),
      toPos: new T.Vector3(...v.pos),
      toLook: new T.Vector3(...v.look),
      t0: performance.now(),
      ms: reduce ? 1 : 1100,
    };
  };
  const ease = (t) => (t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2);

  // ---- Opening and closing a panel ---------------------------------------------------------
  const sheet = document.getElementById('sheet');
  const body = document.getElementById('sheet-body');
  const tag = document.getElementById('tag');
  const hint = document.getElementById('hint');
  if (matchMedia('(hover: none)').matches) hint.textContent = 'Tap anything in the studio';
  let current = null;
  const open = (spot) => {
    current = spot;
    hint.classList.add('gone');
    tag.hidden = true;
    goTo(SPOTS[spot].view);
    body.innerHTML = SPOTS[spot].html();
    sheet.hidden = false;
    document.body.classList.add('open');
    sheet.scrollTop = 0;
    objects
      .querySelectorAll('button')
      .forEach((b) => b.setAttribute('aria-current', b.dataset.spot === spot));
    document.getElementById('back').focus({ preventScroll: true });
  };
  const close = () => {
    if (!current) return;
    current = null;
    sheet.hidden = true;
    document.body.classList.remove('open');
    goTo(HOME);
    objects.querySelectorAll('button').forEach((b) => b.setAttribute('aria-current', false));
  };
  document.getElementById('back').addEventListener('click', close);
  addEventListener('keydown', (e) => e.key === 'Escape' && close());

  // ---- Pointing and clicking in 3D -------------------------------------------------------
  const ray = new T.Raycaster();
  const ptr = new T.Vector2();
  let hovered = null;
  let parallax = { x: 0, y: 0 };
  const hit = (e) => {
    const r = canvas.getBoundingClientRect();
    ptr.set(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
    ray.setFromCamera(ptr, camera);
    const h = ray.intersectObjects(targets, false)[0];
    return h ? h.object.userData.spot : null;
  };
  const setHover = (spot, e) => {
    if (spot !== hovered) {
      if (hovered) glow(hovered, false);
      if (spot) glow(spot, true);
      hovered = spot;
    }
    canvas.classList.toggle('pointing', !!spot);
    if (spot && !current) {
      tag.innerHTML = `${SPOTS[spot].name}<small>${SPOTS[spot].what}</small>`;
      tag.style.left = e.clientX + 'px';
      tag.style.top = e.clientY + 'px';
      tag.hidden = false;
    } else tag.hidden = true;
  };
  canvas.addEventListener('pointermove', (e) => {
    parallax = { x: (e.clientX / innerWidth) * 2 - 1, y: (e.clientY / innerHeight) * 2 - 1 };
    if (e.pointerType === 'mouse') setHover(hit(e), e);
  });
  let down = null;
  canvas.addEventListener('pointerdown', (e) => (down = { x: e.clientX, y: e.clientY }));
  canvas.addEventListener('pointerup', (e) => {
    if (!down || Math.hypot(e.clientX - down.x, e.clientY - down.y) > 8) return;
    const spot = hit(e);
    if (spot) open(spot);
    else if (current) close();
  });

  // ---- Size and the drawing loop -----------------------------------------------------------
  const resize = () => {
    const w = innerWidth;
    const h = innerHeight;
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    // on tall phone screens, step back so the whole room fits
    const tall = w / h < 0.8;
    camera.fov = tall ? 60 : 50;
    camera.updateProjectionMatrix();
    const home = tall ? HOME_TALL : HOME_WIDE;
    if (home !== HOME) {
      HOME = home;
      if (!current) goTo(HOME);
    }
  };
  addEventListener('resize', resize);
  resize();

  // While a panel is open on a wide screen, shift the picture left so the object isn't under it
  // (on phones the panel comes up from the bottom, so the picture moves up instead)
  let shift = 0;
  const applyShift = () => {
    const w = innerWidth;
    const h = innerHeight;
    if (Math.abs(shift) < 0.5) camera.clearViewOffset();
    else if (w > 760) camera.setViewOffset(w, h, shift, 0, w, h);
    else camera.setViewOffset(w, h, 0, shift, w, h);
  };

  // Arriving through the window from The Archivist (archivist.html). A link goes back.
  if (new URLSearchParams(location.search).get('from') === 'archivist') {
    // the page opens on the same view of the room you saw through the window, which fades
    // as the room comes to life and the camera settles in
    camera.position.set(...HOME.pos).add(new T.Vector3(0.15, 0.1, 1.2));
    move = {
      fromPos: camera.position.clone(),
      fromLook: look.clone(),
      toPos: new T.Vector3(...HOME.pos),
      toLook: new T.Vector3(...HOME.look),
      t0: performance.now() + 300,
      ms: reduce ? 1 : 2200,
    };
    // the view through the window (room.css) fades once the room has been drawn
    requestAnimationFrame(() =>
      requestAnimationFrame(() => document.documentElement.classList.add('arrived')),
    );
    const back = document.createElement('a');
    back.className = 'skip back-to-archive';
    back.href = 'experiments/archivist.html?at=studio';
    back.innerHTML = '← <span>Back to the </span>archive';
    document.querySelector('.room-top .logo').after(back);
  }

  const t0 = performance.now();
  const drift = new T.Vector3();
  renderer.setAnimationLoop((now) => {
    if (move) {
      const t = Math.min(1, Math.max(0, (now - move.t0) / move.ms));
      const k = ease(t);
      camera.position.lerpVectors(move.fromPos, move.toPos, k);
      look.lerpVectors(move.fromLook, move.toLook, k);
      if (t === 1) move = null;
    }
    // a gentle sway with the pointer while looking around the room
    if (!current && !move && !reduce) {
      drift.set(parallax.x * 0.25, -parallax.y * 0.12, 0);
      camera.position.lerp(new T.Vector3(...HOME.pos).add(drift), 0.04);
    }
    const want = !current
      ? 0
      : innerWidth > 760
        ? Math.min(230, innerWidth * 0.16)
        : innerHeight * 0.28;
    if (Math.abs(want - shift) > 0.5) {
      shift += (want - shift) * (reduce ? 1 : 0.08);
      applyShift();
    }
    camera.lookAt(look);
    animateDanis(reduce ? 0 : (now - t0) / 1000);
    if (!reduce) {
      const s = (now - t0) / 1000;
      dust.rotation.y = s * 0.01; // the dust drifts slowly
      cap.material.emissiveIntensity = 0.8 + Math.sin(s * 1.3) * 0.12; // the lamp breathes
      shoulder.rotation.z = 0.35 + Math.sin(s * 0.6) * 0.12; // the robot arm moves a little
      elbow.rotation.z = -1.25 + Math.sin(s * 0.8 + 1) * 0.15;
    }
    renderer.render(scene, camera);
  });
})();
