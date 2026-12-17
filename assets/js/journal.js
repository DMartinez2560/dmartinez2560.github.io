/*
 * journal.js - the Journal and Chronicles pages and the home page's journal picks.
 *
 * Data comes from journal-data.js (window.JOURNAL); images are in assets/img/journal/.
 * journal.html (sketchbooks and notebooks) and blog.html, the Chronicles page (everything
 * else), each show a feed; clicking a card, or adding #<entry-id> to either address, opens
 * that entry in the pop-out view (lightbox.js).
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
  // Colour used for each post type (card labels and entry pop-outs).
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

  /* ---------- Journal and Chronicles pages: feed, and entries in the pop-out ----------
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
    // One entry in the pop-out: a single card with the type, title, date and place (and any
    // linked paintings), the caption, then all the photos in two columns. The close button
    // and arrows sit beside it and follow as you scroll, as on paintings.
    const entryView = (e) => {
      const ps = [e.painting, ...(e.morePaintings || [])]
        .map((s) => PT.find((x) => x.id === s))
        .filter(Boolean);
      const cap = e.caption && e.caption.trim();
      return `<div class="jwrap"><article class="ccard jpop">
      <p class="kicker m-0" style="color:${TC[e.type]}">${esc(e.type)}</p><h2${e.title.length > 40 ? ' class="long"' : ''}>${esc(e.title)}</h2>
      <p class="muted">${fmt(e.date)}${e.location ? ' · ' + esc(e.location) : ''} · ${e.images.length} photo${e.images.length === 1 ? '' : 's'}</p>
      ${ps.length ? `<div class="cpls">${ps.map((p) => `<a class="cpl" href="paintings.html#p=${p.id}"><img src="assets/img/paintings/${esc(p.image)}" alt=""><span><b>${esc(p.title)}</b><em>See the painting →</em></span></a>`).join('')}</div>` : ''}
      ${cap ? `<p class="cap">${esc(e.caption)}</p>` : ''}
      ${Lightbox.photos(e.images.map((f) => IMG + f), esc(e.title))}
      </article>
      <div class="pnav">
        <button type="button" data-close aria-label="Close">✕</button>
        <button type="button" data-step="-1" aria-label="Previous entry">←</button>
        <button type="button" data-step="1" aria-label="Next entry">→</button>
      </div></div>`;
    };
    // The address shows the open entry (#<entry-id>), so an entry can be linked to.
    const lb = Lightbox({
      label: 'Journal entry',
      className: 'lb-cards',
      count: () => JL.length,
      render: (i) => entryView(JL[i]),
      onOpen: (i) => history.replaceState(null, '', '#' + JL[i].id),
      onClose: () => history.replaceState(null, '', location.pathname + location.search),
    });
    // The entry's own close button and arrows, beside the card (the shared ones are hidden).
    lb.box.addEventListener('click', (e) => {
      const st = e.target.closest('[data-step]');
      if (st) lb.step(+st.dataset.step);
      else if (e.target.closest('[data-close]')) lb.close();
    });
    // Opens the entry named in the address, if any (clicking a card sets the address).
    const route = () => {
      const i = JL.findIndex((x) => x.id === location.hash.slice(1));
      if (i >= 0) lb.open(i);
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
