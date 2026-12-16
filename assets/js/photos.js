/*
 * photos.js - the Photography page.
 *
 * Data comes from photos-data.js (window.PHOTOS); images are in assets/img/photography/.
 * Each photo hangs as a framed print. Photos that share a "group" form a set,
 * opened at photography.html#set=<name>. Clicking a print opens a larger view
 * with its caption and camera, film and lab details.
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
  const fmt = (d) => {
    const [y, m, dd] = d.split('-');
    return `${MON[+m - 1]} ${+dd}, ${y}`;
  };
  // Untitled photos show only their date.
  const title = (p) => (p.title && p.title !== 'Untitled' ? p.title : '');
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

  // Subject filter buttons, with a count for each subject.
  const subs = ['All', ...[...new Set(PH.flatMap((p) => p.subjects))].sort()];
  fEl.innerHTML =
    '<small>Subject</small>' +
    subs
      .map(
        (s) =>
          `<button class="chip" type="button" data-v="${esc(s)}">${esc(s)}${s === 'All' ? '' : ` <span class="n">${PH.filter((p) => p.subjects.includes(s)).length}</span>`}</button>`,
      )
      .join('');

  // One framed print on the wall.
  const print = (
    p,
  ) => `<button class="print" type="button" data-id="${p.id}" style="--t:${tilt(p.id)}deg" aria-label="${title(p) ? esc(title(p)) + ', ' : 'Photograph, '}${fmt(p.date)}">
  <span class="mat"><img src="${DIR + p.image}" alt="" loading="lazy"></span>
  ${title(p) ? `<span class="hand">${esc(title(p))}</span>` : ''}<span class="when">${fmt(p.date)}</span></button>`;

  // Photos currently on the wall (after the set and subject filters).
  let list = [];
  const draw = () => {
    for (const b of fEl.querySelectorAll('button'))
      b.setAttribute('aria-pressed', String(b.dataset.v === subj));
    list = PH.filter(
      (p) => (!setName || p.set === setName) && (subj === 'All' || p.subjects.includes(subj)),
    );
    wall.innerHTML =
      list.map(print).join('') || '<p class="muted">No photographs in this subject yet.</p>';
    document.getElementById('ph-count').textContent = list.length;
  };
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

  // Set cards below the wall; each opens that set on its own.
  const groups = [...new Set(PH.map((p) => p.set).filter(Boolean))];
  document.getElementById('ph-groups').innerHTML = groups
    .map((g) => {
      const ps = PH.filter((p) => p.set === g);
      const n = ps.length;
      const cover = ps[ps.length - 1];
      return `<a class="setcard" href="#set=${encodeURIComponent(g)}"><span class="mat"><img src="${DIR + cover.image}" alt="" loading="lazy"></span><b>${esc(g)}</b><span class="muted">${fmt(ps[ps.length - 1].date)} · ${n} photo${n > 1 ? 's' : ''}</span></a>`;
    })
    .join('');

  // Shows every photo, or one set when the address ends in #set=<name>.
  const route = () => {
    const m = location.hash.match(/^#set=(.+)$/);
    setName = m ? decodeURIComponent(m[1]) : '';
    if (setName && !groups.includes(setName)) setName = '';
    allBits.forEach((el) => {
      el.hidden = !!setName;
    });
    if (setName) {
      const ps = PH.filter((p) => p.set === setName);
      const d0 = ps[ps.length - 1].date,
        d1 = ps[0].date;
      setHead.hidden = false;
      setHead.innerHTML = `<a class="pill glass" href="#">← All photographs</a><p class="kicker set-kicker">Set</p><h2>${esc(setName)}</h2><p class="muted">${fmt(d0)}${d1 !== d0 ? ' – ' + fmt(d1) : ''}</p>`;
      subj = 'All';
    } else {
      setHead.hidden = true;
      setHead.innerHTML = '';
    }
    draw();
    if (location.hash) scrollTo({ top: document.getElementById('wall-top').offsetTop - 90 });
  };
  addEventListener('hashchange', route);

  // Enlarged view: arrows step through the photos on the wall; Esc closes it.
  const lb = document.getElementById('lb');
  let seq = [],
    cur = 0;
  const open = (id) => {
    seq = list;
    cur = seq.findIndex((p) => p.id === id);
    paint();
    lb.hidden = false;
    document.body.style.overflow = 'hidden';
    lb.querySelector('.x').focus();
  };
  const close = () => {
    lb.hidden = true;
    document.body.style.overflow = '';
  };
  const step = (d) => {
    cur = (cur + d + seq.length) % seq.length;
    paint();
  };
  const paint = () => {
    const p = seq[cur];
    lb.querySelector('.lim').innerHTML = `<img src="${DIR + p.image}" alt="${esc(title(p))}">`;
    const gear = [
      p.camera && ['Camera', p.camera],
      p.film && ['Film', p.film],
      p.lab && ['Lab', p.lab],
    ].filter(Boolean);
    lb.querySelector('.ltx').innerHTML =
      `${title(p) ? `<h2 class="hand big">${esc(title(p))}</h2>` : ''}
    <p class="muted">${fmt(p.date)}${p.set ? ` · <a href="#set=${encodeURIComponent(p.set)}">${esc(p.set)}</a>` : ''}</p>
    ${p.caption && p.caption.trim() ? `<p class="cap">${esc(p.caption)}</p>` : ''}
    <dl class="meta">${gear.map(([a, b]) => `<dt>${a}</dt><dd>${esc(b)}</dd>`).join('')}<dt>Subject</dt><dd>${p.subjects.map(esc).join(', ')}</dd></dl>`;
    lb.querySelectorAll('.ltx a[href^="#set="]').forEach((a) => a.addEventListener('click', close));
  };
  lb.querySelector('.x').onclick = close;
  lb.querySelector('.pv').onclick = () => step(-1);
  lb.querySelector('.nx').onclick = () => step(1);
  lb.addEventListener('click', (e) => {
    if (e.target === lb) close();
  });
  addEventListener('keydown', (e) => {
    if (lb.hidden) return;
    if (e.key === 'Escape') close();
    if (e.key === 'ArrowRight') step(1);
    if (e.key === 'ArrowLeft') step(-1);
  });
  route();
}
