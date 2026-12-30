/*
 * guide.js - little Dani, the 8-bit guide in the bottom-right corner (a test on the
 * Library page for now). Sprites are in experiments/assets/img/guide/: one sheet per language, each with
 * three frames side by side (eyes open, blinking, talking).
 *
 * - Click him and he says hello. He speaks English, Spanish or Japanese, and dresses for each
 *   (his smock, a sombrero vueltiao, a kimono); pick the language in his speech bubble. The
 *   choice is remembered in this browser.
 * - Other scripts make him talk with Guide.say({ en, es, ja }): on the Library he tells the
 *   story of a book when its pop-out opens, and introduces each shelf from its tile. When a
 *   line isn't written in the chosen language, he says so and gives the English.
 * - "Hide me" tucks him into a small round button; clicking that brings him back.
 * - His lines for each page are in LINES below.
 */
(() => {
  const LANGS = { en: 'English', es: 'Español', ja: '日本語' };
  // What he says when clicked, per page and language; he goes through them in turn.
  const LINES = {
    places: {
      en: [
        'Hi! These are the places that made me. Click one on the map and I’ll tell you about it.',
        'Born in Cartagena, raised in Miami, based in Atlanta… and my heart is a little bit in Tokyo, Paris and Milano too.',
      ],
      es: [
        '¡Hola! Estos son los lugares que me formaron. Haz clic en uno del mapa y te cuento.',
        'Nací en Cartagena, crecí en Miami y vivo en Atlanta… y una parte de mí está en Tokio, París y Milán.',
      ],
      ja: [
        'こんにちは！ここは私をつくった場所です。地図の場所をクリックしてね。',
        'カルタヘナ生まれ、マイアミ育ち、今はアトランタ。でも心の一部は東京、パリ、ミラノにもあります。',
      ],
    },
    library: {
      en: [
        "Hi! I'm Dani. Welcome to my library. Click any book and I'll tell you its story.",
        'The shelves up top are how I think about my books: what is open on my desk, what I keep going back to, what is next.',
        'Psst, try me in Spanish or Japanese. I dress for the occasion.',
      ],
      es: [
        '¡Hola! Soy Dani, de Cartagena. Bienvenido a mi biblioteca. Haz clic en un libro y te cuento su historia.',
        'Mira mi sombrero vueltiao: es de la costa del Caribe colombiano, como yo.',
        'Tengo libros en cinco idiomas, pero en español solo unos pocos. ¡Busca Meditaciones y El mito de Sísifo!',
      ],
      ja: [
        'こんにちは！ダニです。私の本棚へようこそ。本をクリックすると、その本の話をします。',
        '東京に住んでいたころ、日本語を勉強しました。だから日本語の本もたくさんあります。',
        'げんき、とびら… 日本語の教科書は今でも本棚にあります。がんばります！',
      ],
    },
  };
  const NOT_TRANSLATED = {
    es: 'Esto todavía no lo he traducido, así que te lo cuento en inglés: ',
    ja: 'これはまだ翻訳していないので、英語で話しますね：',
  };
  const page = document.body.dataset.page;
  const still = matchMedia('(prefers-reduced-motion: reduce)').matches;
  const store = (k, v) => {
    try {
      return v === undefined ? localStorage.getItem(k) : localStorage.setItem(k, v);
    } catch {}
  };
  let lang = LANGS[store('guide-lang')] ? store('guide-lang') : 'en';
  let hidden = store('guide') === 'off';
  let turn = 0;

  // ---- Build him ------------------------------------------------------------------------
  const el = document.createElement('div');
  el.className = 'guide';
  el.innerHTML = `
    <div class="gbubble glass" role="status" aria-live="polite" hidden>
      <button type="button" class="gx" aria-label="Close">✕</button>
      <p class="gtext"></p>
      <div class="gfoot">
        <span class="glangs">${Object.entries(LANGS)
          .map(([k, n]) => `<button type="button" data-lang="${k}">${n}</button>`)
          .join('')}</span>
        <button type="button" class="ghide">Hide me</button>
      </div>
    </div>
    <button type="button" class="dani" aria-label="Little Dani: click to talk"><span></span></button>
    <button type="button" class="gback" aria-label="Bring little Dani back" title="Bring little Dani back"><span></span></button>`;
  document.body.append(el);
  const bubble = el.querySelector('.gbubble');
  const text = el.querySelector('.gtext');
  const sprite = el.querySelector('.dani span');

  const dress = () => {
    el.dataset.lang = lang;
    for (const b of el.querySelectorAll('.glangs button'))
      b.setAttribute('aria-pressed', String(b.dataset.lang === lang));
  };
  const show = () => {
    el.classList.toggle('away', hidden);
    if (hidden) hush();
  };
  // ---- Talking: the text types itself out while his mouth moves ----------------------
  let typing;
  const frame = (n) => (sprite.dataset.f = n); // 0 eyes open, 1 blink, 2 talking
  const hush = () => {
    clearInterval(typing);
    frame(0);
    bubble.hidden = true;
  };
  const say = (line) => {
    if (hidden) return;
    let s = typeof line === 'string' ? line : line[lang];
    if (!s && typeof line === 'object') s = (NOT_TRANSLATED[lang] || '') + line.en;
    clearInterval(typing);
    bubble.hidden = false;
    bubble.scrollTop = 0;
    if (still) {
      text.textContent = s;
      return;
    }
    let i = 0;
    text.textContent = '';
    const step = lang === 'ja' ? 1 : 2; // characters per tick
    typing = setInterval(() => {
      i += step;
      text.textContent = s.slice(0, i);
      frame(i % 4 < 2 ? 2 : 0);
      if (i >= s.length) {
        clearInterval(typing);
        frame(0);
      }
    }, 28);
    // clicking the bubble shows the whole line at once
    bubble.onclick = (e) => {
      if (e.target.closest('button')) return;
      clearInterval(typing);
      text.textContent = s;
      frame(0);
    };
  };

  // Blink now and then
  if (!still)
    setInterval(() => {
      if (sprite.dataset.f !== '2' && Math.random() < 0.5) {
        frame(1);
        setTimeout(() => sprite.dataset.f === '1' && frame(0), 160);
      }
    }, 2600);

  // Dress him and show him (or keep him tucked away) now that everything above exists
  dress();
  show();

  // ---- Clicks on him and his bubble -----------------------------------------------------
  let last = null; // the last thing he said, to repeat in a new language
  const speak = (line) => {
    last = line;
    say(line);
  };
  el.addEventListener('click', (e) => {
    if (e.target.closest('.dani')) {
      const lines = (LINES[page] || LINES.library)[lang];
      speak(lines[turn++ % lines.length]);
    } else if (e.target.closest('.gx')) {
      hush();
    } else if (e.target.closest('.glangs button')) {
      lang = e.target.closest('button').dataset.lang;
      store('guide-lang', lang);
      dress();
      // say the same thing again in the new language, or hello
      if (last && typeof last === 'object') say(last);
      else {
        turn = 0;
        speak((LINES[page] || LINES.library)[lang][turn++]);
      }
    } else if (e.target.closest('.ghide')) {
      hidden = true;
      store('guide', 'off');
      show();
    } else if (e.target.closest('.gback')) {
      hidden = false;
      store('guide', 'on');
      show();
      speak((LINES[page] || LINES.library)[lang][0]);
    }
  });

  window.Guide = {
    say: speak,
    hush,
    get on() {
      return !hidden;
    },
    get lang() {
      return lang;
    },
  };
})();
