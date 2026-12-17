/*
 * photos.js - the Photography page.
 *
 * Data comes from photos-data.js (window.PHOTOS); images are in assets/img/photography/.
 * Each photo hangs as a framed print. Each category (the photo's "subjects") is a set,
 * opened at photography.html#set=<category>, which shows only that category (no filter).
 * The same categories are the filter buttons under All photographs. Photos marked
 * highlight: true appear under Highlights, between the sets and All photographs.
 * Inside a category, a menu of all categories sits beside the wall (catnav).
 * Each set card has its own cover; no two sets share one.
 * Titles are kept in the data but not shown for now.
 * Clicking a print opens the pop-out view (lightbox.js) with its caption and
 * camera, film and lab details.
 */
{
  const PH = (window.PHOTOS || [])
    .slice()
    .sort((a, b) => b.date.localeCompare(a.date) || b.id.localeCompare(a.id));
  const DIR = 'assets/img/photography/';
  const esc = (s) =>
    String(s ?? '').replace(
      /[&<>"']/g,
      (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c],
    );
  const MON = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
  // 'YYYY-MM-DD' shows as "Mar 7, 2026"; 'YYYY-MM' (day unknown) as "Mar 2026".
  const fmt = (d) => {
    const [y, m, dd] = d.split('-');
    return dd ? `${MON[+m - 1]} ${+dd}, ${y}` : `${MON[+m - 1]} ${y}`;
  };
  // Titles are hidden for now. To bring them back: (p.title !== 'Untitled' ? p.title : '').
  const title = () => '';
  // A small tilt for each print, always the same for the same photo.
  const tilt = (id) => {
    let h = 0;
    for (const c of id) h = (h * 31 + c.charCodeAt(0)) % 997;
    return ((h % 7) - 3) * 0.35;
  };

  const wall = document.getElementById('wall');
  const fEl = document.getElementById('ph-sub');
  const setHead = document.getElementById('set-head');
  const allBits = document.querySelectorAll('[data-all]');
  let subj = 'All',
    setName = '';

  // Custom order inside some categories (otherwise newest first):
  //   first   photos (by id or title) shown at the top, in this order
  //   oldest  true to show oldest first
  const CAT_ORDER = {
    Interiors: { oldest: true },
    People: { first: ['m027'] },
    'Music and shows': { first: ['Stillblue', 'Silly Goose'] },
  };
  const ordered = (c, ps) => {
    const o = CAT_ORDER[c];
    if (!o) return ps;
    let out = o.oldest ? ps.slice().reverse() : ps;
    if (o.first) {
      // Rank by the first entry the photo's id or title starts with; others keep their order after.
      const rank = (p) => {
        const i = o.first.findIndex((f) => p.id === f || (p.title || '').startsWith(f));
        return i < 0 ? o.first.length : i;
      };
      out = out.map((p, i) => [p, i]).sort((a, b) => rank(a[0]) - rank(b[0]) || a[1] - b[1]).map((x) => x[0]);
    }
    return out;
  };

  // Categories, most photos first. Used for the sets and the filter buttons.
  const inCat = (c) => PH.filter((p) => p.subjects.includes(c));
  const cats = [...new Set(PH.flatMap((p) => p.subjects))].sort(
    (a, b) => inCat(b).length - inCat(a).length || a.localeCompare(b),
  );
  fEl.innerHTML =
    '<small class="flabel">Category</small>' +
    ['All', ...cats]
      .map(
        (s) =>
          `<button class="chip" type="button" data-v="${esc(s)}">${esc(s)}${s === 'All' ? '' : ` <span class="n">${inCat(s).length}</span>`}</button>`,
      )
      .join('');

  // One framed print on the wall.
  const print = (
    p,
  ) => `<button class="print" type="button" data-id="${p.id}" style="--t:${tilt(p.id)}deg" aria-label="${title(p) ? esc(title(p)) + ', ' : 'Photograph, '}${fmt(p.date)}">
  <span class="mat"><img src="${DIR + p.image}" alt="" loading="lazy"></span>
  </button>`;

  // Photos currently on the wall (after the set and subject filters).
  let list = [];
  const draw = () => {
    for (const b of fEl.querySelectorAll('button'))
      b.setAttribute('aria-pressed', String(b.dataset.v === subj));
    list = PH.filter(
      (p) =>
        (!setName || p.subjects.includes(setName)) && (subj === 'All' || p.subjects.includes(subj)),
    );
    const cat = setName || (subj !== 'All' && subj);
    if (cat) list = ordered(cat, list);
    document.getElementById('ph-count').textContent = list.length;
    deal(true);
  };
  // Deals the prints into fixed columns (1-3, by the wall's width). Unlike CSS columns, a
  // print never moves to another column when the photos above it finish loading.
  let cols = 0;
  const deal = (force) => {
    const max = setName ? 2 : 3;
    const n = Math.max(1, Math.min(max, Math.floor((wall.clientWidth + 40) / 340)));
    if (!force && n === cols) return;
    cols = n;
    const c = Array.from({ length: n }, () => []);
    list.forEach((p, i) => c[i % n].push(print(p)));
    wall.innerHTML = list.length
      ? c.map((x) => `<div class="col">${x.join('')}</div>`).join('')
      : '<p class="muted">No photographs in this category yet.</p>';
  };
  addEventListener('resize', () => deal());
  fEl.addEventListener('click', (e) => {
    const b = e.target.closest('button');
    if (b) {
      subj = b.dataset.v;
      draw();
    }
  });
  wall.addEventListener('click', (e) => {
    const b = e.target.closest('.print');
    if (b) open(b.dataset.id);
  });

  // Set cards above the wall: one per category. Each cover is a photo no other set uses:
  // a highlighted photo if one is free, otherwise the newest free photo.
  const used = new Set();
  document.getElementById('ph-groups').innerHTML = cats
    .map((c) => {
      const ps = inCat(c);
      const free = ps.filter((p) => !used.has(p.id));
      const cover = free.find((p) => p.highlight) || free[0] || ps[0];
      used.add(cover.id);
      return `<a class="setcard" href="#set=${encodeURIComponent(c)}"><span class="mat"><img src="${DIR + cover.image}" alt="" loading="lazy"></span><b>${esc(c)}</b><span class="muted">${ps.length} photo${ps.length > 1 ? 's' : ''}</span></a>`;
    })
    .join('');

  // Highlights: the photos marked highlight: true, as large prints.
  const hl = PH.filter((p) => p.highlight);
  const hlEl = document.getElementById('ph-high');
  hlEl.closest('section').hidden = !hl.length;
  hlEl.innerHTML = hl.map(print).join('');
  hlEl.addEventListener('click', (e) => {
    const b = e.target.closest('.print');
    if (b) open(b.dataset.id, hl);
  });

  // Category menu shown beside the wall inside a set.
  const side = document.getElementById('ph-side');
  const layout = document.getElementById('ph-layout');

  // Shows every photo, or one set when the address ends in #set=<name>.
  const route = () => {
    const m = location.hash.match(/^#set=(.+)$/);
    setName = m ? decodeURIComponent(m[1]) : '';
    if (setName && !cats.includes(setName)) setName = '';
    allBits.forEach((el) => {
      el.hidden = !!setName;
    });
    side.hidden = !setName;
    layout.classList.toggle('in-set', !!setName);
    side.innerHTML = setName
      ? '<small class="flabel">Categories</small>' +
        cats
          .map(
            (c) =>
              `<a href="#set=${encodeURIComponent(c)}"${c === setName ? ' aria-current="true"' : ''}>${esc(c)} <span class="n">${inCat(c).length}</span></a>`,
          )
          .join('') +
        '<a class="back" href="#">← All photographs</a>'
      : '';
    if (setName) {
      setHead.hidden = false;
      setHead.innerHTML = `<a class="pill glass" href="#">← All photographs</a><p class="kicker set-kicker">Category</p><h2>${esc(setName)}</h2>`;
      subj = 'All';
    } else {
      setHead.hidden = true;
      setHead.innerHTML = '';
    }
    draw();
    if (location.hash) scrollTo({ top: document.getElementById('wall-top').offsetTop - 90 });
  };
  addEventListener('hashchange', route);

  // Pop-out view: arrows step through the photos on the wall; Esc closes it.
  let seq = [];
  const paint = (i) => {
    const p = seq[i];
    const gear = [
      p.camera && ['Camera', p.camera],
      p.film && ['Film', p.film],
      p.lab && ['Lab', p.lab],
    ].filter(Boolean);
    return `<div class="lim"><img src="${DIR + p.image}" alt="${esc(title(p))}"></div>
    <div class="ltx">
    <p class="muted">${fmt(p.date)}</p>
    ${p.caption && p.caption.trim() ? `<p class="cap">${esc(p.caption)}</p>` : ''}
    <dl class="meta">${gear.map(([a, b]) => `<dt>${a}</dt><dd>${esc(b)}</dd>`).join('')}<dt>Category</dt><dd>${p.subjects.map((c) => `<a href="#set=${encodeURIComponent(c)}">${esc(c)}</a>`).join(', ')}</dd></dl></div>`;
  };
  const lb = Lightbox({ label: 'Photo', count: () => seq.length, render: paint });
  // Opens a photo; the arrows step through `from` (the wall, or the highlights).
  const open = (id, from = list) => {
    seq = from;
    lb.open(seq.findIndex((p) => p.id === id));
  };
  route();
}
