/*
 * wander.js - the Wander page: every painting, photograph, journal page and Chronicles
 * picture hung on one wall, with no labels, in a mixed order and in different sizes.
 *
 * The pieces hang in staggered columns, each in the same blue frame as the photographs.
 * The order, sizes and spacing come from a fixed random sequence, so the wall looks the same on
 * every visit (change SEED for a different hang). Clicking a piece opens it as large as
 * the screen allows, with a small link to where it lives on the site.
 */
{
  const SEED = 7;
  // Small repeatable random number generator (mulberry32): same SEED, same wall.
  let s = SEED;
  const rnd = () => {
    s = (s + 0x6d2b79f5) | 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  const esc = (t) =>
    String(t ?? '').replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]);

  // Everything on the wall: { src, alt, href, where }
  const items = [
    ...window.PAINTINGS.filter((p) => p.image).map((p) => ({
      src: 'assets/img/paintings/' + p.image,
      alt: p.title,
      href: 'paintings.html#p=' + p.id,
      where: 'See it in Paintings',
    })),
    ...window.PHOTOS.map((p) => ({
      src: 'assets/img/photography/' + p.image,
      alt: 'Photograph',
      href: 'photography.html',
      where: 'More in Photography',
    })),
    // Journal: each entry's first page; Chronicles: each post's first picture
    ...window.JOURNAL.filter((e) => e.images.length).map((e) => ({
      src: 'assets/img/journal/' + e.images[0],
      alt: e.title,
      href: window.entryUrl(e),
      where: window.JOURNAL_TYPES.includes(e.type) ? 'Read it in the Journal' : 'Read it in Chronicles',
    })),
  ];
  // Shuffle (Fisher-Yates) so paintings, photos and pages are mixed along the wall.
  for (let i = items.length - 1; i > 0; i--) {
    const j = Math.floor(rnd() * (i + 1));
    [items[i], items[j]] = [items[j], items[i]];
  }
  // Each piece gets a fixed size (a share of its column's width), a side to lean towards
  // and a gap above it, so the columns stagger like pieces hung by hand.
  const look = items.map(() => ({
    w: 55 + Math.round(rnd() * 45), // % of the column
    side: ['flex-start', 'center', 'flex-end'][Math.floor(rnd() * 3)],
    gap: 50 + Math.round(rnd() * 130), // px above it
  }));
  const piece = (it, i) => `<button type="button" class="hung" data-i="${i}" aria-label="${esc(it.alt)}"
    style="width:${look[i].w}%; align-self:${look[i].side}; margin-top:${look[i].gap}px">
    <img src="${esc(it.src)}" alt="" loading="lazy"></button>`;

  // Deals the pieces into 2-4 columns (by screen width), in order; each column starts at a
  // different height. Redrawn only when the number of columns changes.
  const hang = document.getElementById('hang');
  let cols = 0;
  const draw = () => {
    const n = innerWidth >= 1300 ? 4 : innerWidth >= 900 ? 3 : 2;
    if (n === cols) return;
    cols = n;
    const c = Array.from({ length: n }, () => []);
    items.forEach((it, i) => c[i % n].push(piece(it, i)));
    hang.innerHTML = c
      .map((x, k) => `<div class="hcol" style="padding-top:${[0, 120, 40, 180][k]}px">${x.join('')}</div>`)
      .join('');
  };
  draw();
  addEventListener('resize', draw);

  const lb = Lightbox({
    label: 'Enlarged view',
    className: 'lb-wall',
    count: () => items.length,
    render: (i) => `<figure class="wfull m-0"><img src="${esc(items[i].src)}" alt="${esc(items[i].alt)}">
      <a href="${items[i].href}">${items[i].where} →</a></figure>`,
  });
  hang.addEventListener('click', (e) => {
    const b = e.target.closest('.hung');
    if (b) lb.open(+b.dataset.i);
  });
}
