/*
 * app.js - shared script for the painting pages, the home page and the Library.
 *
 * Every page sets <body data-page="..."> and this file runs only the block
 * for that page. Paintings and series come from data.js (window.PAINTINGS and
 * window.SERIES); images are in assets/img/paintings/ and assets/img/books/.
 *
 * Painting and series pages are single templates: the part of the address
 * after "#" picks what to show, e.g. painting.html#ammoudi-bay.
 */
{
  const P = window.PAINTINGS,
    S = window.SERIES,
    B = window.BOOKS.filter((b) => !b.hide); // books marked hide: true stay off the shelf
  const IMG = 'assets/img/paintings/'; // painting images
  const BOOK_IMG = 'assets/img/books/'; // book covers
  // Escape text before inserting it as HTML.
  const esc = (v) =>
    String(v ?? '').replace(
      /[&<>"']/g,
      (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c],
    );
  // Small helpers: year of a painting, a series by id, the paintings in a series, the city in a location.
  const yr = (p) => p.date.slice(0, 4);
  const ser = (s) => S.find((x) => x.id === s);
  const inSeries = (s) =>
    P.filter((p) => p.series.includes(s)).sort(
      (a, b) => (a.seriesOrder || 99) - (b.seriesOrder || 99),
    );
  const city = (loc) => loc.split(',').pop().trim();

  // One painting tile (framed image + label) linking to its painting page.
  const tile = (p) =>
    `<a class="tile" href="painting.html#${esc(p.id)}"><div class="box">${
      p.image
        ? `<span class="frame"><img src="${IMG + esc(p.image)}" alt="${esc(p.title)}" loading="lazy"></span>`
        : `<span class="ph">Image to add<br>${esc(p.title)}</span>`
    }</div><div class="lab"><b>${esc(p.title)}</b><span>${yr(p)} · ${esc(p.approach)}</span></div></a>`;

  const grid = (list) => `<div class="grid alt">${list.map(tile).join('')}</div>`;

  // One series card (cover image, name, count) linking to its series page.
  const seriesCard = (x) =>
    `<a class="scard" href="painting-series.html#${x.id}"><img src="${IMG + x.coverImage}" alt=""><span class="row"><span><b>${esc(x.title)}</b><span class="muted">${inSeries(x.id).length} paintings · ${esc(x.when)}</span></span><span class="go" aria-hidden="true">→</span></span></a>`;

  const page = document.body.dataset.page;

  /* ---------- Home (index.html): newest paintings and the series cards ---------- */
  if (page === 'home') {
    const recent = P.filter((p) => p.image).slice(0, 6);
    document.getElementById('recent').innerHTML = grid(recent);
    document.getElementById('home-series').innerHTML = S.map(seriesCard).join('');
  }

  /* ---------- Paintings (paintings.html): series, subject and year panels, then the filterable gallery ---------- */
  if (page === 'paintings') {
    // Current filter state: subject, approach (plein air / studio) and view (grid or by year).
    const st = { sub: 'All', a: 'All', view: 'grid' };
    const subs = ['People', 'Places', 'Landscape', 'Expressive'];
    const years = [...new Set(P.map(yr))];
    document.getElementById('series').innerHTML = S.map(seriesCard).join('');
    document.getElementById('subjects').innerHTML = subs
      .map(
        (s, i) =>
          `<a href="#all" class="stile s${i}" data-sub="${s}"><b>${s}</b><span>${P.filter((p) => p.subjects.includes(s)).length} paintings</span></a>`,
      )
      .join('');
    document.getElementById('years').innerHTML = years
      .map(
        (y) =>
          `<a href="#all" class="ybtn" data-year="${y}"><b>${y}</b><span>${P.filter((p) => yr(p) === y).length}</span></a>`,
      )
      .join('');
    // Builds a row of filter buttons and redraws the gallery when one is clicked.
    const chips = (id, key, opts) => {
      const el = document.getElementById(id);
      el.innerHTML = opts
        .map((o) => `<button class="chip" type="button" data-v="${o}">${o}</button>`)
        .join('');
      el.addEventListener('click', (e) => {
        const b = e.target.closest('button');
        if (b) {
          st[key] = b.dataset.v;
          draw();
        }
      });
    };
    chips('f-sub', 'sub', ['All', ...subs]);
    chips('f-a', 'a', ['All', 'Plein air', 'Studio']);
    chips('f-view', 'view', ['Grid', 'By year']);
    // Marks the active buttons and redraws the gallery.
    const draw = () => {
      for (const [id, key] of [
        ['f-sub', 'sub'],
        ['f-a', 'a'],
        ['f-view', 'view'],
      ])
        for (const b of document.querySelectorAll('#' + id + ' button'))
          b.setAttribute(
            'aria-pressed',
            String(
              b.dataset.v.toLowerCase().replace('by year', 'years') ===
                String(st[key]).toLowerCase() || b.dataset.v === st[key],
            ),
          );
      // Marks the subject tile that matches the subject filter.
      for (const t of document.querySelectorAll('#subjects [data-sub]'))
        t.setAttribute('aria-current', String(t.dataset.sub === st.sub));
      const list = P.filter(
        (p) =>
          (st.sub === 'All' || p.subjects.includes(st.sub)) &&
          (st.a === 'All' || p.approach === st.a),
      );
      document.getElementById('shown').textContent = list.length;
      document.getElementById('gallery').innerHTML =
        st.view === 'years'
          ? years
              .map((y) => {
                const l = list.filter((p) => yr(p) === y);
                return l.length
                  ? `<div class="yrow"><div class="ycol"><span class="yball">${y}</span><span class="muted">${l.length} paintings</span></div>${grid(l)}</div>`
                  : '';
              })
              .join('')
          : grid(list);
    };
    document.getElementById('f-view').addEventListener('click', (e) => {
      const b = e.target.closest('button');
      if (b) {
        st.view = b.dataset.v === 'By year' ? 'years' : 'grid';
        draw();
      }
    });
    document.getElementById('subjects').addEventListener('click', (e) => {
      const a = e.target.closest('[data-sub]');
      if (a) {
        st.sub = a.dataset.sub;
        st.view = 'grid';
        draw();
      }
    });
    document.getElementById('years').addEventListener('click', (e) => {
      if (e.target.closest('[data-year]')) {
        st.view = 'years';
        st.sub = 'All';
        st.a = 'All';
        draw();
      }
    });
    draw();
  }

  /* ---------- Painting series (painting-series.html#<series-id>): header, notes, facts and each painting in turn ---------- */
  if (page === 'painting-series') {
    const show = () => {
      const x = ser(location.hash.slice(1)) || S[0];
      const list = inSeries(x.id);
      document.title = x.title + ' · Daniel Enrique Martinez';
      document.getElementById('s-name').textContent = x.title;
      const sn = document.getElementById('s-note');
      if (sn) {
        sn.textContent = x.note || '';
        sn.hidden = !x.note;
      }
      document.getElementById('s-count').textContent = list.length + ' paintings';
      document.getElementById('s-when').textContent = x.when;
      // Places and route are left out when they haven't been written yet.
      const sw = document.getElementById('s-where');
      sw.textContent = x.where || '';
      sw.hidden = !x.where;
      document.getElementById('s-hero').src = IMG + x.headerImage;
      document.getElementById('f-when').textContent = x.when;
      const route =
        x.route || [...new Set(list.map((p) => p.location).filter(Boolean))].join(' · ');
      document.getElementById('f-route').textContent = route;
      document.getElementById('f-route').parentElement.hidden = !route;
      document.getElementById('f-approach').textContent = [
        ...new Set(list.map((p) => p.approach)),
      ].join(' and ');
      document.getElementById('s-order').textContent = x.ordered
        ? 'In the order they were painted'
        : 'The paintings';
      document.getElementById('works').innerHTML = list
        .map(
          (p, i) =>
            `<article class="work${i % 2 ? ' rev' : ''}"><a class="pic" href="painting.html#${p.id}"><span class="blob ${i % 2 ? 'b' : 'r'}"></span>${p.stagedImage ? `<img class="staged" src="${IMG + p.stagedImage}" alt="${esc(p.title)} on a shelf">` : p.image ? `<span class="mat"><span class="frame"><img src="${IMG + p.image}" alt="${esc(p.title)}"></span></span>` : `<span class="mat"><span class="ph">Image to add</span></span>`}</a><div class="txt"><div class="num"><span class="${i % 2 ? 'b' : 'r'}">${i + 1}</span><span class="muted">${esc(p.location || 'Location to add')}</span></div><h3><a href="painting.html#${p.id}">${esc(p.title)}</a></h3></div></article>`,
        )
        .join('');
      document.getElementById('others').innerHTML = S.filter((o) => o.id !== x.id)
        .map(seriesCard)
        .join('');
      window.scrollTo(0, 0);
    };
    addEventListener('hashchange', show);
    show();
  }

  /* ---------- Painting (painting.html#<painting-id>): the painting, its facts, previous/next and related paintings ---------- */
  if (page === 'painting') {
    const show = () => {
      const sorted = [...P].sort((a, b) => b.date.localeCompare(a.date));
      const p =
        P.find((x) => x.id === location.hash.slice(1)) || P.find((x) => x.id === 'ammoudi-bay');
      const i = sorted.indexOf(p);
      document.title = p.title + ' · Daniel Enrique Martinez';
      document.getElementById('p-title').textContent = p.title;
      document.getElementById('p-crumb').textContent = p.title;
      document.getElementById('p-art').innerHTML = p.image
        ? `<span class="frame big"><img src="${IMG + p.image}" alt="${esc(p.title)}"></span>`
        : `<span class="ph big">Image to add</span>`;
      const month = new Date(+p.date.slice(0, 4), +p.date.slice(5, 7) - 1, 1).toLocaleString(
        'en-US',
        {
          month: 'long',
          year: 'numeric',
        },
      );
      document.getElementById('p-chips').innerHTML = [
        `<span class="pill ink">${month}</span>`,
        `<span class="pill solid">${esc(p.approach)}</span>`,
        p.location ? `<span class="pill glass">${esc(p.location)}</span>` : '',
        ...p.series.map(
          (s) => `<a class="pill red" href="painting-series.html#${s}">${esc(ser(s).title)}</a>`,
        ),
      ].join('');
      document.getElementById('p-facts').innerHTML = [
        ['Date', month],
        ['Approach', p.approach],
        ['Subject', p.subjects.join(', ')],
        ['Location', p.location ? esc(p.location) : ''],
        ['People', p.people.length ? esc(p.people.join(', ')) : ''],
        ['Medium', p.medium ? esc(p.medium) : ''],
        ['Size', p.size ? esc(p.size) : ''],
      ]
        .filter(([k, v]) => v)
        .map(
          ([k, v]) =>
            `<div><dt>${k}</dt><dd>${k === 'Location' || k === 'People' || k === 'Medium' || k === 'Size' ? v : esc(v)}</dd></div>`,
        )
        .join('');
      document.getElementById('p-more').innerHTML = p.stagedImage
        ? `<h3>More photos</h3><img src="${IMG + p.stagedImage}" alt="${esc(p.title)} on a shelf">`
        : '';
      const prev = sorted[i - 1],
        next = sorted[i + 1];
      document.getElementById('p-nav').innerHTML =
        (prev
          ? `<a class="pill glass" href="painting.html#${prev.id}">← ${esc(prev.title)}</a>`
          : '<span></span>') +
        (next
          ? `<a class="pill glass" href="painting.html#${next.id}">${esc(next.title)} →</a>`
          : '');
      // Related rows: same series, same city, same people, same subject (no painting repeats).
      const used = new Set([p.id]);
      const pick = (list) =>
        list
          .filter((x) => !used.has(x.id))
          .slice(0, 4)
          .map((x) => (used.add(x.id), x));
      const groups = [];
      for (const s of p.series) {
        const l = pick(inSeries(s));
        if (l.length) groups.push(['From the series ' + ser(s).title, l, `painting-series.html#${s}`]);
      }
      if (p.location) {
        const c = city(p.location);
        const l = pick(P.filter((x) => x.location && city(x.location) === c));
        if (l.length) groups.push(['Also painted in ' + c, l]);
      }
      for (const who of p.people) {
        const l = pick(P.filter((x) => x.people.includes(who)));
        if (l.length) groups.push(['More with ' + who, l]);
      }
      for (const s of p.subjects) {
        const l = pick(P.filter((x) => x.subjects.includes(s) && x.image));
        if (l.length) groups.push(['More ' + s.toLowerCase(), l]);
      }
      document.getElementById('related').innerHTML = groups
        .map(
          ([h, l, link]) =>
            `<section class="rel"><div class="relhead"><h3>${esc(h)}</h3>${link ? `<a class="pill glass" href="${link}">See the series</a>` : ''}</div>${grid(l)}</section>`,
        )
        .join('');
      window.scrollTo(0, 0);
    };
    addEventListener('hashchange', show);
    show();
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
