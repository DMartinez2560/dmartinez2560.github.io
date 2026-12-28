/*
 * library.js - the Library page (library.html). Books come from library-data.js
 * (window.BOOKS); images are in assets/img/library/ (c-<img>.jpg covers, s-<img>.jpg staged
 * photos).
 *
 * - Counts the books for the numbers under the title, the shelf tiles and the cards.
 * - Draws the five shelves. "On my desk" and "Always open" show each book large, with the
 *   staged photo and Dani's note; the other shelves are walls of covers (a red dot marks a
 *   book with a note).
 * - Clicking a book opens the pop-out (lightbox.js): the staged photo with the details and
 *   the note. The arrows step through the books on that shelf.
 * - Little Dani (guide.js), if he's out, tells each book's story when its pop-out opens and
 *   introduces a shelf when its tile is clicked.
 * - A subject or language card shows only those books on the shelves and glides down to
 *   them; the rail on the left shows the choice, with ✕ to clear it, and marks the shelf on
 *   screen. Shelves left empty by a choice are hidden.
 */
{
  const BOOKS = window.BOOKS.filter((b) => !b.hide); // books marked hide: true stay off
  const IMG = 'assets/img/library/';
  const still = matchMedia('(prefers-reduced-motion: reduce)').matches;
  const esc = (v) =>
    String(v ?? '').replace(
      /[&<>"']/g,
      (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c],
    );

  // The shelves, in order: the tile on the page links to #key. "big" shelves show each book
  // with its photo and note; the others are walls of covers.
  const SHELVES = [
    { key: 'desk', name: 'On my desk', shelf: 'In progress', big: true },
    { key: 'open', name: 'Always open', shelf: 'Regular browser', big: true },
    { key: 'next', name: 'Next up', shelf: 'Next up' },
    { key: 'read', name: 'Read', shelf: 'Read' },
    { key: 'long', name: 'From long ago', shelf: 'Archived' },
  ];
  // What little Dani (guide.js) says about each shelf when its tile is clicked
  const SHELF_LINES = {
    desk: {
      en: "On my desk: the books I'm making my way through right now.",
      es: 'En mi escritorio: los libros que estoy leyendo ahora mismo.',
      ja: '机の上：今読み進めている本たちです。',
    },
    open: {
      en: 'Always open: never finished, always in rotation. My art books for inspiration.',
      es: 'Siempre abiertos: nunca los termino, siempre vuelvo a ellos. Mis libros de arte para inspirarme.',
      ja: 'いつも開いている本：読み終わることはなく、何度も手に取るインスピレーションの画集です。',
    },
    next: {
      en: "Next up: what I've got slated, waiting their turn.",
      es: 'Lo siguiente: los que ya tengo en fila, esperando su turno.',
      ja: '次に読む本：順番を待っている本たちです。',
    },
    read: {
      en: 'Read: finished, each with a story of where it came from.',
      es: 'Leídos: terminados, cada uno con la historia de dónde vino.',
      ja: '読んだ本：どれも、どこから来たかの物語があります。',
    },
    long: {
      en: 'From long ago: books I read a while back and only half remember.',
      es: 'De hace tiempo: libros que leí hace años y recuerdo a medias.',
      ja: '昔読んだ本：ずいぶん前に読んで、半分くらい覚えている本です。',
    },
  };
  const NO_NOTE = {
    en: "I haven't written about this one yet. Soon!",
    es: 'Todavía no he escrito sobre este. ¡Pronto!',
    ja: 'この本についてはまだ書いていません。もうすぐ！',
  };
  const guide = () => window.Guide && window.Guide.on; // is little Dani out?
  const SHORT = { English: 'EN', Spanish: 'ES', French: 'FR', Italian: 'IT', Japanese: 'JA' };
  const plural = (n) => `${n} book${n === 1 ? '' : 's'}`;

  // The current choice from the cards: subjects (a list) and/or a language.
  let pick = { subjects: null, label: '', lang: '' };
  const shown = (b) =>
    (!pick.subjects || pick.subjects.includes(b.subject)) && (!pick.lang || b.lang === pick.lang);
  const onShelf = (s) => BOOKS.filter((b) => b.shelf === s.shelf && shown(b));

  // ---- Counts ------------------------------------------------------------------------
  const subjectsOf = (card) => card.dataset.subjects.split(',').map((x) => x.trim());
  for (const c of document.querySelectorAll('.scard')) {
    const sub = subjectsOf(c);
    c.querySelector('.cnt').textContent = plural(
      BOOKS.filter((b) => sub.includes(b.subject)).length,
    );
  }
  for (const c of document.querySelectorAll('.lcard')) {
    c.querySelector('.cnt').textContent = plural(
      BOOKS.filter((b) => b.lang === c.dataset.lang).length,
    );
  }

  // ---- The shelves -------------------------------------------------------------------
  const tags = (b) =>
    `<span class="tag lang">${SHORT[b.lang] || esc(b.lang)}</span><span class="tag">${esc(b.subject)}</span>`;
  const by = (b) => [b.author, b.publisher].filter(Boolean).map(esc).join(' · ');
  const card = (b, i, key) => `<article class="bcard">
      <button type="button" class="open" data-shelf="${key}" data-i="${i}" aria-label="${esc(b.title)}: open">
        <img class="staged" src="${IMG}s-${esc(b.img)}.jpg" alt="${esc(b.title)} on the shelf" width="1200" height="800" loading="lazy">
      </button>
      <div class="bt">
        <h3>${esc(b.title)}</h3>
        ${by(b) ? `<p class="muted">${by(b)}</p>` : ''}
        <div>${tags(b)}</div>
        ${b.note ? `<p class="note">${esc(b.note)}</p>` : ''}
      </div>
    </article>`;
  const cover = (
    b,
    i,
    key,
  ) => `<button type="button" class="cv open" data-shelf="${key}" data-i="${i}">
      <img src="${IMG}c-${esc(b.img)}.jpg" alt="" width="600" height="${b.h || 800}" loading="lazy">
      <span>${esc(b.title)}${b.note ? '<i class="dot" title="Has a note"></i>' : ''}</span>
    </button>`;

  const booksEl = document.getElementById('books');
  const railShelves = document.getElementById('rail-shelves');
  const railFilter = document.getElementById('rail-filter');
  const lists = {}; // the books shown on each shelf, for the pop-out's arrows

  const draw = () => {
    let html = '';
    let rail = '';
    let total = 0;
    for (const s of SHELVES) {
      const list = (lists[s.key] = onShelf(s));
      total += list.length;
      rail += `<a href="#${s.key}"${list.length ? '' : ' class="none"'}>${s.name}<span>${list.length}</span></a>`;
      if (!list.length) continue;
      html += `<section class="shelf" id="${s.key}" aria-labelledby="h-${s.key}">
        <div class="sh"><h2 id="h-${s.key}">${s.name}</h2><span class="cnt">${plural(list.length)}</span></div>
        <div class="${s.big ? 'big' : 'wall'}">${list.map((b, i) => (s.big ? card : cover)(b, i, s.key)).join('')}</div>
      </section>`;
    }
    booksEl.innerHTML =
      html ||
      `<p class="empty">No books here yet. <button type="button" class="clear">Show all books</button></p>`;
    railShelves.innerHTML = rail;
    const chosen = [pick.label, pick.lang].filter(Boolean);
    railFilter.innerHTML = chosen.length
      ? `<small>Showing</small>${chosen.map((c) => `<span class="pickd">${esc(c)}</span>`).join('')}<button type="button" class="clear">✕ Show all</button>`
      : '';
    for (const c of document.querySelectorAll('.scard'))
      c.setAttribute('aria-pressed', String(c.dataset.subjects === pick.subjectsKey));
    for (const c of document.querySelectorAll('.lcard'))
      c.setAttribute('aria-pressed', String(c.dataset.lang === pick.lang));
    watch();
  };

  // Glide to an element (or jump, for people who prefer less motion).
  const go = (el) =>
    el && el.scrollIntoView({ behavior: still ? 'auto' : 'smooth', block: 'start' });

  // ---- Choosing ------------------------------------------------------------------------
  document.addEventListener('click', (e) => {
    const sc = e.target.closest('.scard');
    const lc = e.target.closest('.lcard');
    const clear = e.target.closest('.clear');
    const tile = e.target.closest('.wrow[data-shelf], .rail a');
    if (sc) {
      const same = pick.subjectsKey === sc.dataset.subjects;
      pick = same
        ? { ...pick, subjects: null, subjectsKey: '', label: '' }
        : {
            ...pick,
            subjects: subjectsOf(sc),
            subjectsKey: sc.dataset.subjects,
            label: sc.querySelector('b').textContent,
          };
      draw();
      go(document.getElementById('shelves'));
    } else if (lc) {
      pick = { ...pick, lang: pick.lang === lc.dataset.lang ? '' : lc.dataset.lang };
      draw();
      go(document.getElementById('shelves'));
    } else if (clear) {
      pick = { subjects: null, subjectsKey: '', label: '', lang: '' };
      draw();
      go(document.getElementById('shelves'));
    } else if (tile) {
      e.preventDefault();
      const key = tile.getAttribute('href').slice(1);
      // A shelf hidden by a choice: show everything again so the shelf is there
      if (!document.getElementById(key)) {
        pick = { subjects: null, subjectsKey: '', label: '', lang: '' };
        draw();
      }
      go(document.getElementById(key));
      history.replaceState(null, '', '#' + key);
      if (guide() && tile.matches('.wrow')) window.Guide.say(SHELF_LINES[key]);
    }
  });

  // ---- The rail: mark the shelf on screen ---------------------------------------------
  let io;
  const watch = () => {
    if (io) io.disconnect();
    io = new IntersectionObserver(
      (entries) => {
        for (const en of entries) {
          if (!en.isIntersecting) continue;
          for (const a of railShelves.querySelectorAll('a'))
            a.toggleAttribute('aria-current', a.getAttribute('href') === '#' + en.target.id);
        }
      },
      { rootMargin: '-40% 0px -55% 0px' },
    );
    document.querySelectorAll('.shelf').forEach((s) => io.observe(s));
  };

  // ---- The pop-out -----------------------------------------------------------------------
  let open = [];
  const lb = Lightbox({
    label: 'Book',
    className: 'lb-book',
    count: () => open.length,
    // Little Dani tells the book's story (in his language), or says there's no note yet
    onOpen: (i) => {
      const b = open[i];
      if (guide())
        window.Guide.say(b.note ? { en: b.note, es: b.note_es, ja: b.note_ja } : NO_NOTE);
    },
    onClose: () => window.Guide && window.Guide.hush(),
    render: (i) => {
      const b = open[i];
      const s = SHELVES.find((x) => x.shelf === b.shelf);
      const other = b.same && BOOKS.find((x) => x.img === b.same);
      return `<div class="lim"><img src="${IMG}s-${esc(b.img)}.jpg" alt="${esc(b.title)} on the shelf"></div>
        <div class="ltx">
          <p class="kicker m-0">${esc(s ? s.name : b.shelf)}</p>
          <h2>${esc(b.title)}</h2>
          ${by(b) ? `<p class="muted">${by(b)}</p>` : ''}
          <div>${tags(b)}</div>
          ${
            !b.note
              ? '<p class="muted">No note yet.</p>'
              : guide()
                ? `<details class="note"><summary>Little Dani is telling this one ↘ <u>read it here</u></summary><p>${esc(b.note)}</p></details>`
                : `<p class="note">${esc(b.note)}</p>`
          }
          ${other ? `<p class="muted">Also on the shelf in ${esc(other.lang)}: <i>${esc(other.title)}</i></p>` : ''}
        </div>`;
    },
  });
  booksEl.addEventListener('click', (e) => {
    const o = e.target.closest('.open');
    if (!o) return;
    open = lists[o.dataset.shelf];
    lb.open(+o.dataset.i);
  });

  draw();
  // Arriving with a shelf in the address (library.html#read): go to it once it's drawn.
  if (location.hash.length > 1) go(document.getElementById(location.hash.slice(1)));
}
