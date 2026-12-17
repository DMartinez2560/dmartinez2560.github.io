/*
 * app.js - shared script for the Paintings page, the home page and the Library.
 *
 * Every page sets <body data-page="..."> and this file runs only the block
 * for that page. Paintings and books come from data.js (window.PAINTINGS and
 * window.BOOKS); images are in assets/img/paintings/ and assets/img/books/.
 *
 * Clicking a painting tile opens the pop-out view (lightbox.js) with the painting's
 * details and its journal posts. paintings.html#p=<painting-id> opens it directly.
 */
{
  const P = window.PAINTINGS,
    B = window.BOOKS.filter((b) => !b.hide); // books marked hide: true stay off the shelf
  const IMG = 'assets/img/paintings/'; // painting images
  const BOOK_IMG = 'assets/img/books/'; // book covers
  // Escape text before inserting it as HTML.
  const esc = (v) =>
    String(v ?? '').replace(
      /[&<>"']/g,
      (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c],
    );
  // Year of a painting.
  const yr = (p) => p.date.slice(0, 4);

  // One painting tile (framed image + label). Clicking it opens the pop-out view;
  // without JavaScript the link still goes to the Paintings page.
  const tile = (p, i = 0) =>
    `<a class="tile" href="paintings.html#p=${esc(p.id)}" data-pid="${esc(p.id)}"${i % 2 ? ' style="--c:var(--sky)"' : ''}><div class="box">${
      p.image
        ? `<span class="frame"><img src="${IMG + esc(p.image)}" alt="${esc(p.title)}" loading="lazy"></span>`
        : `<span class="ph">Image to add<br>${esc(p.title)}</span>`
    }</div><div class="lab"><b>${esc(p.title)}</b><span>${yr(p)} · ${esc(p.approach)}</span></div></a>`;
  const grid = (list) => `<div class="grid alt">${list.map((p) => tile(p)).join('')}</div>`;

  const page = document.body.dataset.page;

  /* ---------- Pop-out view of a painting (Home and Paintings) ---------- */
  const MONTHS = ['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October', 'November', 'December'];
  const monthOf = (p) => MONTHS[+p.date.slice(5, 7) - 1] + ' ' + yr(p);
  const J = window.JOURNAL || [];
  const paintingView = (p) => {
    const posts = J.filter((e) => e.painting === p.id || (e.morePaintings || []).includes(p.id)).sort(
      (a, b) => a.date.localeCompare(b.date),
    );
    const facts = [
      ['Date', monthOf(p)],
      ['Approach', p.approach],
      ['Subject', p.subjects.join(', ')],
      ['Location', p.location],
      ['People', p.people.join(', ')],
      ['Medium', p.medium],
      ['Size', p.size],
    ].filter(([, v]) => v);
    const day = (e) =>
      `${MONTHS[+e.date.slice(5, 7) - 1]} ${+e.date.slice(8, 10)}, ${e.date.slice(0, 4)}`;
    // The painting as large as the screen allows. Below it, the "Beyond the canvas" card
    // peeks up from the bottom of the screen with the painting's name; it holds the details,
    // then each journal post about the painting with its photos in two columns. The close
    // button, arrows and a blue ↓ (scrolls down to the card) sit to the right and follow as
    // you scroll.
    return `<div class="ppop">
      ${p.image ? `<span class="pframe"><img src="${IMG + esc(p.image)}" alt="${esc(p.title)}"></span>` : ''}
      <div class="pnav">
        <button type="button" data-close aria-label="Close">✕</button>
        <button type="button" data-step="-1" aria-label="Previous painting">←</button>
        <button type="button" data-step="1" aria-label="Next painting">→</button>
        <button type="button" class="bdown" data-down aria-label="Scroll down to Beyond the canvas">↓</button>
      </div>
      <article class="ccard beyond">
        <div class="bbar">
          <b>${esc(p.title)}</b>
          <span>Beyond the canvas</span>
        </div>
        <dl class="meta bfacts">${facts.map(([k, v]) => `<div><dt>${k}</dt><dd>${esc(v)}</dd></div>`).join('')}</dl>
        ${posts
          .map(
            (e) => `<section class="lpost">
            <p class="lpm"><b>${day(e)}</b>${e.location ? ' · ' + esc(e.location) : ''}</p>
            ${e.caption && e.caption.trim() ? `<p class="cap">${esc(e.caption)}</p>` : ''}
            ${Lightbox.photos(e.images.map((f) => 'assets/img/journal/' + esc(f)))}
            <a class="pill glass self-start" href="${entryUrl(e)}">Open the post →</a></section>`,
          )
          .join('')}
      </article>
    </div>`;
  };
  // Opens the pop-out for any painting tile inside `host`, stepping through `getList()`.
  const popOut = (host, getList) => {
    let seq = [];
    const lb = Lightbox({
      label: 'Painting',
      className: 'lb-cards',
      count: () => seq.length,
      render: (i) => paintingView(seq[i]),
    });
    // Scale each painting to fill its row, including images smaller than the screen: the
    // largest size that fits both limits set on .pframe img in main.css.
    lb.box.addEventListener(
      'load',
      (e) => {
        const img = e.target;
        if (!img.matches('.ppop > .pframe img')) return;
        const cs = getComputedStyle(img);
        // On phones the width limit is 100% of the frame's column
        const maxW = cs.maxWidth.endsWith('%')
          ? img.closest('.ppop').clientWidth - 20
          : parseFloat(cs.maxWidth);
        const k = Math.min(
          maxW / img.naturalWidth,
          parseFloat(cs.maxHeight) / img.naturalHeight,
        );
        if (k > 0) img.style.width = Math.floor(img.naturalWidth * k) + 'px';
      },
      true,
    );
    // The painting's own arrows and close button (the shared ones are hidden for paintings).
    lb.box.addEventListener('click', (e) => {
      const st = e.target.closest('[data-step]');
      if (st) lb.step(+st.dataset.step);
      else if (e.target.closest('[data-close]')) lb.close();
      else if (e.target.closest('[data-down]'))
        lb.box.querySelector('.beyond').scrollIntoView({ behavior: 'smooth', block: 'start' });
    });
    const openId = (id) => {
      seq = getList();
      const i = seq.findIndex((x) => x.id === id);
      if (i >= 0) lb.open(i);
    };
    host.addEventListener('click', (e) => {
      const t = e.target.closest('[data-pid]');
      if (t) {
        e.preventDefault();
        openId(t.dataset.pid);
      }
    });
    return openId;
  };

  /* ---------- Home (index.html): newest paintings, as many as fit in one row ---------- */
  if (page === 'home') {
    const recent = P.filter((p) => p.image).slice(0, 8);
    const host = document.getElementById('recent');
    let shown = [],
      cols = 0;
    const fit = () => {
      // Same sizes as the .grid in main.css: tiles at least 190px wide, 32px apart.
      const n = Math.max(1, Math.min(recent.length, Math.floor((host.clientWidth + 32) / (190 + 32))));
      if (n === cols) return;
      cols = n;
      shown = recent.slice(0, n);
      host.innerHTML = grid(shown);
    };
    fit();
    addEventListener('resize', fit);
    popOut(host, () => shown);
  }

  /* ---------- Paintings (paintings.html): category filter, optional year filter, gallery ---------- */
  if (page === 'paintings') {
    // Current filters; the gallery is newest first.
    const st = { sub: 'All', year: 'All' };
    const subs = ['People', 'Places', 'Landscape', 'Expressive'];
    const years = [...new Set(P.map(yr))];
    const bySub = () => P.filter((p) => st.sub === 'All' || p.subjects.includes(st.sub));
    let list = [];

    // Category buttons, each with a count.
    const fSub = document.getElementById('f-sub');
    fSub.innerHTML = ['All', ...subs]
      .map(
        (s) =>
          `<button class="chip" type="button" data-v="${s}">${s}${s === 'All' ? '' : ` <span class="n">${P.filter((p) => p.subjects.includes(s)).length}</span>`}</button>`,
      )
      .join('');
    // Year buttons (under "More filters"), redrawn for the chosen category.
    const fYear = document.getElementById('f-year');
    const drawYears = () => {
      const l = bySub();
      fYear.innerHTML = ['All', ...years.filter((y) => l.some((p) => yr(p) === y))]
        .map(
          (y) =>
            `<button class="chip" type="button" data-v="${y}" aria-pressed="${y === st.year}">${y}${y === 'All' ? '' : ` <span class="n">${l.filter((p) => yr(p) === y).length}</span>`}</button>`,
        )
        .join('');
    };
    // "More filters" shows or hides the year row.
    const more = document.getElementById('f-more');
    more.addEventListener('click', () => {
      const open = more.getAttribute('aria-expanded') !== 'true';
      more.setAttribute('aria-expanded', String(open));
      document.getElementById('f-year-row').hidden = !open;
    });

    const gal = document.getElementById('gallery');
    const draw = () => {
      for (const b of fSub.querySelectorAll('button'))
        b.setAttribute('aria-pressed', String(b.dataset.v === st.sub));
      drawYears();
      list = bySub().filter((p) => st.year === 'All' || yr(p) === st.year);
      document.getElementById('shown').textContent = list.length;
      gal.innerHTML = list.length
        ? `<div class="grid">${list.map((p, i) => tile(p, i)).join('')}</div>`
        : '<p class="muted">No paintings here yet.</p>';
    };
    fSub.addEventListener('click', (e) => {
      const b = e.target.closest('button');
      if (!b) return;
      st.sub = b.dataset.v;
      if (st.year !== 'All' && !bySub().some((p) => yr(p) === st.year)) st.year = 'All';
      draw();
    });
    fYear.addEventListener('click', (e) => {
      const b = e.target.closest('button');
      if (!b) return;
      st.year = b.dataset.v;
      draw();
    });
    draw();

    // Pop-out view; paintings.html#p=<id> opens a painting directly.
    const openId = popOut(gal, () => list);
    const fromHash = () => {
      const m = location.hash.match(/^#p=(.+)$/);
      if (m) {
        if (!list.some((p) => p.id === m[1])) {
          st.sub = 'All';
          st.year = 'All';
          draw();
        }
        openId(decodeURIComponent(m[1]));
        history.replaceState(null, '', location.pathname);
      }
    };
    addEventListener('hashchange', fromHash);
    fromHash();
  }

  /* ---------- Library (library.html): the bookshelf with its subject filter ---------- */
  if (page === 'library') {
    const tags = ['All', ...new Set(B.map((b) => b.subject))];
    let cur = 'All';
    const f = document.getElementById('f-tag');
    f.innerHTML = tags
      .map((t) => `<button class="chip" type="button" data-v="${t}">${t}</button>`)
      .join('');
    const draw = () => {
      for (const b of f.querySelectorAll('button'))
        b.setAttribute('aria-pressed', String(b.dataset.v === cur));
      const list = B.filter((b) => cur === 'All' || b.subject === cur);
      document.getElementById('count').textContent = list.length;
      document.getElementById('shelf').innerHTML =
        `<div class="grid alt">${list.map((b) => `<div class="tile"><div class="box"><span class="frame"><img src="${BOOK_IMG + b.image}" alt="Cover of ${esc(b.title)}" loading="lazy"></span></div><div class="lab"><b>${esc(b.title)}</b><span>${esc(b.author)}</span><span>${esc(b.subject)} · ${esc(b.status)}</span></div></div>`).join('')}</div>`;
    };
    f.addEventListener('click', (e) => {
      const b = e.target.closest('button');
      if (b) {
        cur = b.dataset.v;
        draw();
      }
    });
    draw();
  }
}
