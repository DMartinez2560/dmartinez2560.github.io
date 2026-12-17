/*
 * journal.js - the Journal page and the "From the journal" block on painting pages.
 *
 * Data comes from journal-data.js (window.JOURNAL); images are in assets/img/journal/.
 * journal.html shows the feed; journal.html#<entry-id> opens one entry.
 * On painting.html, posts whose "painting" field matches the painting are listed.
 * On the home page, entries marked featured: true are shown under "From the Journal".
 */
{
  const J = (window.JOURNAL || [])
    .slice()
    .sort((a, b) => b.date.localeCompare(a.date) || b.id.localeCompare(a.id));
  const PT = window.PAINTINGS || [];
  const IMG = 'assets/img/journal/';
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
  // Colour used for each post type (filter chips, card labels).
  const TC = {
    Paintings: 'var(--red)',
    Sketchbook: 'var(--blue)',
    'Notebooks and ideas': '#8a5cf6',
    'Life drawing': 'var(--coral)',
    Studio: '#1e9e5a',
  };
  const page = document.body.dataset.page;
  // Caption text for the card, without the first line when that line is just the title.
  const rest = (e) => {
    const c = (e.caption || '').trim();
    const i = c.indexOf('\n');
    const first = i < 0 ? c : c.slice(0, i);
    return first.length > 70 ? c : i < 0 ? '' : c.slice(i + 1).trim();
  };

  /* ---------- Journal page: filters, masonry feed and single-entry view ---------- */
  if (page === 'journal') {
    const types = ['All', ...Object.keys(TC).filter((t) => J.some((e) => e.type === t))];
    const years = ['All', ...[...new Set(J.map((e) => e.date.slice(0, 4)))].sort().reverse()];
    let fT = 'All',
      fY = 'All';
    const tEl = document.getElementById('j-type'),
      yEl = document.getElementById('j-year');
    tEl.innerHTML =
      '<small>Show</small>' +
      types
        .map(
          (t) =>
            `<button class="chip" type="button" data-v="${esc(t)}">${esc(t)}${t === 'All' ? '' : ` <span class="n">${J.filter((e) => e.type === t).length}</span>`}</button>`,
        )
        .join('');
    yEl.innerHTML = years
      .map((y) => `<button class="chip" type="button" data-v="${y}">${y}</button>`)
      .join('');
    // One feed card: first photo, type, date, title and caption.
    const card = (e) => `<a class="jc" href="#${e.id}" style="--c:${TC[e.type]}">
    <span class="jimg">${e.images[0] ? `<img src="${IMG + e.images[0]}" alt="${esc(e.title)}" loading="lazy">` : ''}${e.images.length > 1 ? `<span class="cnt">${e.images.length} photos</span>` : ''}</span>
    <span class="jt"><span class="jm"><b style="color:${TC[e.type]}">${esc(e.type)}</b> · ${fmt(e.date)}${e.location ? ' · ' + esc(e.location) : ''}</span>
    <span class="jh">${esc(e.title)}</span>
    ${rest(e) ? `<span class="jcap">${esc(rest(e))}</span>` : ''}
    </span></a>`;
    const drawList = () => {
      for (const b of tEl.querySelectorAll('button'))
        b.setAttribute('aria-pressed', String(b.dataset.v === fT));
      for (const b of yEl.querySelectorAll('button'))
        b.setAttribute('aria-pressed', String(b.dataset.v === fY));
      const list = J.filter(
        (e) => (fT === 'All' || e.type === fT) && (fY === 'All' || e.date.startsWith(fY)),
      );
      document.getElementById('j-count').textContent = list.length;
      feedList = list;
      layout();
    };
    let feedList = [],
      cols = 0;
    // Deals cards into 1-3 columns depending on the screen width.
    const layout = (force) => {
      const f = document.getElementById('j-feed');
      const n = f.clientWidth > 900 ? 3 : f.clientWidth > 560 ? 2 : 1;
      if (
        !force &&
        n === cols &&
        f.dataset.len === String(feedList.length) &&
        f.dataset.key === fT + fY
      )
        return;
      cols = n;
      f.dataset.len = feedList.length;
      f.dataset.key = fT + fY;
      const c = Array.from({ length: n }, () => []);
      feedList.forEach((e, i) => c[i % n].push(card(e)));
      f.innerHTML = c.map((x) => `<div class="col">${x.join('')}</div>`).join('');
    };
    addEventListener('resize', () => layout());
    tEl.addEventListener('click', (e) => {
      const b = e.target.closest('button');
      if (b) {
        fT = b.dataset.v;
        drawList();
      }
    });
    yEl.addEventListener('click', (e) => {
      const b = e.target.closest('button');
      if (b) {
        fY = b.dataset.v;
        drawList();
      }
    });

    // One entry: photo gallery, caption, linked paintings, newer/older links.
    const drawEntry = (e) => {
      const i = J.indexOf(e),
        newer = J[i - 1],
        older = J[i + 1];
      const p = e.painting && PT.find((x) => x.id === e.painting);
      const others = (e.morePaintings || []).map((s) => PT.find((x) => x.id === s)).filter(Boolean);
      document.getElementById('j-entry').innerHTML = `
      <p><a class="pill glass" href="#">← All entries</a></p>
      <header class="eh"><p class="kicker m-0" style="color:${TC[e.type]}">${esc(e.type)}</p><h1>${esc(e.title)}</h1>
      <p class="muted">${fmt(e.date)}${e.location ? ' · ' + esc(e.location) : ''} · ${e.images.length} photo${e.images.length === 1 ? '' : 's'}</p></header>
      <div class="gal" tabindex="0" aria-label="Photos">${e.images.map((f, k) => `<figure><span class="frame"><img src="${IMG + f}" alt="${esc(e.title)}, photo ${k + 1}"></span></figure>`).join('')}</div>
      ${e.images.length > 1 ? `<div class="galnav"><button type="button" data-d="-1" aria-label="Previous photo">←</button><button type="button" data-d="1" aria-label="Next photo">→</button><span class="muted">Scroll or use the arrows</span></div>` : ''}
      <div class="ebody">
        <div class="etext"><p class="kicker m-0 mb-6">Caption, as posted</p>${e.caption && e.caption.trim() ? `<p class="cap">${esc(e.caption)}</p>` : '<p class="muted">No caption.</p>'}</div>
        <aside class="eside glass">${p ? `<p class="kicker m-0 mb-8">${others.length ? 'The paintings' : 'The painting'}</p><a class="pl" href="painting.html#${p.id}"><img src="assets/img/paintings/${esc(p.image)}" alt=""><b>${esc(p.title)}</b><span>Open the painting page →</span></a>${others.map((o) => `<a class="pl mt-14" href="painting.html#${o.id}"><img src="assets/img/paintings/${esc(o.image)}" alt=""><b>${esc(o.title)}</b><span>Open the painting page →</span></a>`).join('')}` : `<p class="kicker m-0 mb-8">${esc(e.type)}</p><p class="muted">From the ${e.type === 'Sketchbook' ? 'sketchbooks' : e.type.toLowerCase()}, ${e.date.slice(0, 4)}.</p>`}</aside>
      </div>
      <nav class="enav">${newer ? `<a class="pill glass" href="#${newer.id}">← Newer: ${esc(newer.title.slice(0, 40))}</a>` : '<span></span>'}${older ? `<a class="pill glass" href="#${older.id}">Older: ${esc(older.title.slice(0, 40))} →</a>` : ''}</nav>`;
      const g = document.querySelector('#j-entry .gal');
      for (const b of document.querySelectorAll('#j-entry .galnav button'))
        b.onclick = () =>
          g.scrollBy({ left: g.clientWidth * 0.8 * +b.dataset.d, behavior: 'smooth' });
      g.addEventListener('keydown', (ev) => {
        if (ev.key === 'ArrowRight') g.scrollBy({ left: g.clientWidth * 0.8 });
        if (ev.key === 'ArrowLeft') g.scrollBy({ left: -g.clientWidth * 0.8 });
      });
    };
    // Shows the feed, or one entry when the address ends in #<entry-id>.
    const route = () => {
      const e = J.find((x) => x.id === location.hash.slice(1));
      document.getElementById('j-list').hidden = !!e;
      document.getElementById('j-entry').hidden = !e;
      if (e) {
        drawEntry(e);
        window.scrollTo(0, 0);
      }
    };
    drawList();
    addEventListener('hashchange', route);
    route();
  }

  /* ---------- Home page: the featured entries ("From the Journal") ---------- */
  if (page === 'home') {
    const host = document.getElementById('home-journal');
    // Shortens a caption to about n characters, ending at a word.
    const clip = (t, n) => (t.length > n ? t.slice(0, t.lastIndexOf(' ', n)) + '…' : t);
    // Splits a caption into its first sentence (or line) and the rest.
    const split = (t) => {
      const m = t.match(/^[\s\S]*?(?:[.!?]["”]?(?=\s)|\n)/);
      const head = m ? m[0] : t;
      return [head.trim(), t.slice(head.length).trim()];
    };
    const picks = J.filter((e) => e.featured);
    host.closest('section').hidden = !picks.length;
    host.innerHTML = picks
      .map(
        (e) => `<a class="jpick glass" href="journal.html#${e.id}">
      <span class="jimg">${e.images[0] ? `<img src="${IMG + e.images[0]}" alt="" loading="lazy">` : ''}</span>
      <span class="jt"><span class="jm"><b style="color:${TC[e.type]}">${esc(e.type)}</b> · ${fmt(e.date)}</span>
      <b class="jh">${esc(clip(split(e.caption || e.title)[0], 110))}</b>
      ${split(e.caption || '')[1] ? `<span class="muted">${esc(clip(split(e.caption)[1].replace(/\s+/g, ' '), 160))}</span>` : ''}</span></a>`,
      )
      .join('');
  }

  /* ---------- Painting page: posts about this painting ---------- */
  if (page === 'painting') {
    const host = document.getElementById('p-ig');
    const draw = () => {
      const s = location.hash.slice(1);
      const list = J.filter((e) => e.painting === s || (e.morePaintings || []).includes(s)).sort(
        (a, b) => a.date.localeCompare(b.date),
      );
      host.hidden = !list.length;
      host.innerHTML = list.length
        ? `<h2>From the journal</h2><p class="muted intro-note">Photos and captions from when this painting was first posted.</p>` +
          list
            .map(
              (e) => `<article class="pig glass">
      <div class="pgal">${e.images.map((f) => `<img src="${IMG + f}" alt="${esc(e.title)}" loading="lazy">`).join('')}</div>
      <div class="ptx"><p class="muted"><b>${fmt(e.date)}</b>${e.location ? ' · ' + esc(e.location) : ''}</p>${e.caption && e.caption.trim() ? `<p class="cap">${esc(e.caption)}</p>` : ''}<a class="pill glass self-start" href="journal.html#${e.id}">Open in the Journal →</a></div></article>`,
            )
            .join('')
        : '';
    };
    addEventListener('hashchange', draw);
    draw();
  }
}
