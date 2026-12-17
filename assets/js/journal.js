/*
 * journal.js - the Journal and Chronicles pages and the home page's journal picks.
 *
 * Data comes from journal-data.js (window.JOURNAL); images are in assets/img/journal/.
 * journal.html (sketchbooks and notebooks) and blog.html, the Chronicles page (everything else), each show a feed;
 * adding #<entry-id> to either address opens one entry.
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

  /* ---------- Journal and Chronicles pages: masonry feed and single-entry view ----------
     journal.html shows the types in window.JOURNAL_TYPES (sketchbook, notebooks);
     blog.html shows all the other types (paintings, life drawing, studio). */
  if (page === 'journal' || page === 'blog') {
    const mine = (e) => window.JOURNAL_TYPES.includes(e.type) === (page === 'journal');
    const JL = J.filter(mine);
    // One feed card: first photo, type, date, title and caption.
    const card = (e) => `<a class="jc" href="#${e.id}" style="--c:${TC[e.type]}">
    <span class="jimg">${e.images[0] ? `<img src="${IMG + e.images[0]}" alt="${esc(e.title)}" loading="lazy">` : ''}${e.images.length > 1 ? `<span class="cnt">${e.images.length} photos</span>` : ''}</span>
    <span class="jt"><span class="jm"><b style="color:${TC[e.type]}">${esc(e.type)}</b> · ${fmt(e.date)}${e.location ? ' · ' + esc(e.location) : ''}</span>
    <span class="jh">${esc(e.title)}</span>
    ${rest(e) ? `<span class="jcap">${esc(rest(e))}</span>` : ''}
    </span></a>`;
    const drawList = () => {
      document.getElementById('j-count').textContent = JL.length;
      feedList = JL;
      layout();
    };
    let feedList = [],
      cols = 0;
    // Deals cards into 1-3 columns depending on the screen width.
    const layout = (force) => {
      const f = document.getElementById('j-feed');
      const n = f.clientWidth > 900 ? 3 : f.clientWidth > 560 ? 2 : 1;
      if (!force && n === cols && f.dataset.len === String(feedList.length)) return;
      cols = n;
      f.dataset.len = feedList.length;
      const c = Array.from({ length: n }, () => []);
      feedList.forEach((e, i) => c[i % n].push(card(e)));
      f.innerHTML = c.map((x) => `<div class="col">${x.join('')}</div>`).join('');
    };
    addEventListener('resize', () => layout());
    // One entry: photo gallery, caption, linked paintings, newer/older links.
    const drawEntry = (e) => {
      const i = JL.indexOf(e),
        newer = JL[i - 1],
        older = JL[i + 1];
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
        <aside class="eside glass">${p ? `<p class="kicker m-0 mb-8">${others.length ? 'The paintings' : 'The painting'}</p><a class="pl" href="paintings.html#p=${p.id}"><img src="assets/img/paintings/${esc(p.image)}" alt=""><b>${esc(p.title)}</b><span>See the painting →</span></a>${others.map((o) => `<a class="pl mt-14" href="paintings.html#p=${o.id}"><img src="assets/img/paintings/${esc(o.image)}" alt=""><b>${esc(o.title)}</b><span>See the painting →</span></a>`).join('')}` : `<p class="kicker m-0 mb-8">${esc(e.type)}</p><p class="muted">From the ${e.type === 'Sketchbook' ? 'sketchbooks' : e.type.toLowerCase()}, ${e.date.slice(0, 4)}.</p>`}</aside>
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
      const e = JL.find((x) => x.id === location.hash.slice(1));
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
        (e) => `<a class="jpick glass" href="${entryUrl(e)}">
      <span class="jimg">${e.images[0] ? `<img src="${IMG + e.images[0]}" alt="" loading="lazy">` : ''}</span>
      <span class="jt"><span class="jm"><b style="color:${TC[e.type]}">${esc(e.type)}</b> · ${fmt(e.date)}</span>
      <b class="jh">${esc(clip(split(e.caption || e.title)[0], 110))}</b>
      ${split(e.caption || '')[1] ? `<span class="muted">${esc(clip(split(e.caption)[1].replace(/\s+/g, ' '), 160))}</span>` : ''}</span></a>`,
      )
      .join('');
  }
}
