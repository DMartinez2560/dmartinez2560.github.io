/*
 * places.js - the Places page (places.html), a MOCKUP.
 *
 * PLACES below is the whole page: each place gets a pin on the map and a card under it.
 * - x and y are where the pin sits on the map image, in % of its width and height.
 * - side is which side of the pin its name goes on ('left' or 'right'), to keep names apart.
 * - story is what little Dani says when the place is clicked: en, plus es and ja once written.
 * - from (optional) is what on the site comes from there, shown under the map when the place
 *   is picked: painting ids from data.js, journal entry ids from journal-data.js, and book
 *   ids (their img name) from library-data.js.
 * Each card shows the story's first sentence. Clicking a pin or a card selects that place and
 * little Dani tells its story. If he's hidden, the card opens and shows the story itself.
 */
const PLACES = [
  {
    id: 'cartagena',
    name: 'Cartagena',
    country: 'Colombia',
    tag: 'Where I was born',
    x: 18.5,
    y: 65,
    side: 'right',
    story: {
      en: 'Mi bella Cartagena, where I was born in front of the Caribbean waves and coastal sun. Though lesser known abroad, the coast of Colombia has a very distinct way of speaking and a local culture that sets it apart from the rest of Colombia. Most of my family is from here, and though I didn’t grow up there, it truly feels like home.',
    },
  },
  {
    id: 'miami',
    name: 'Miami',
    country: 'United States',
    tag: 'Where I grew up',
    x: 17.6,
    y: 50,
    side: 'right',
    story: {
      en: 'Miami… where I spent my childhood, and probably the place that most shapes my cultural identity. A melting pot of Latino cultures, I truly resonate with the 305 identity and feel like Mr. Worldwide himself. I grew up around Cubans, Venezuelans, Mexicans, Dominicans and so on, and for most of my life I thought this mix of cultures was quite normal. It wasn’t until I left Miami that I realized how unique a place it is. My studies and career eventually led me away from Miami, and while I do miss it, it no longer feels like home.',
    },
  },
  {
    id: 'atlanta',
    name: 'Atlanta',
    country: 'United States',
    tag: 'Home base, for now',
    x: 16.8,
    y: 42.1,
    side: 'right',
    from: {
      paintings: [
        'el-viejo-rafa',
        'bon-ton',
        'aso-at-piedmont-park',
        'rohan-at-cafe-intermezzo',
        'isabelle-at-morningside',
      ],
      journal: ['ig116', 'ig123', 'ig107', 'ig091'],
      books: ['mushroom-people'],
    },
    story: {
      en: 'Atlanta, my current base of operations. I didn’t really expect to end up here, but I’ve made many great friends and built a nice life here. While I miss some of the cosmopolitan side of the other places I’ve lived, I’m happy here for now, and there are many thriving art scenes that are a delight to be a part of. I feel grateful to be in such a diverse and interesting city, and I love to draw attention to and share all the great local spots!',
    },
  },
  {
    id: 'tokyo',
    name: 'Tokyo',
    country: 'Japan',
    tag: 'Where I lived and worked',
    x: 93.9,
    y: 40.2,
    side: 'left',
    from: {
      paintings: ['shikoku-no-omoide'],
      journal: ['ig048'],
      books: ['eisaku-note', 'egon-schiele', 'jojo6251', 'tobira'],
    },
    story: {
      en: 'Japan, the country of many of the artistic and engineering inspirations that have shaped me since childhood. It has played a large role in my life: I’ve been studying Japanese since high school, and I’ve lived and worked there at Honda Research Institute. Though distant geographically and culturally from any of my heritage, it has played a huge role in shaping the person I’ve become and how I create. I have many close friends from there, so forgetting the language is not an option, and I do my best to keep studying and keep my Japanese up.',
    },
  },
  {
    id: 'paris',
    name: 'Paris',
    country: 'France',
    tag: 'A second lens',
    x: 46.7,
    y: 27.5,
    side: 'left',
    from: {
      paintings: [
        'au-relais-paris',
        'mathieu-in-his-kitchen',
        'victoria-maria-2',
        'parc-caillebotte',
      ],
      journal: ['ig129'],
      books: ['rodin-and-eroticism', 'degas', 'ateliers-dartistes-a-paris', 'gustave-caillebotte'],
    },
    story: {
      en: 'France… I’m drawn here more by intrigue in my artistic inspirations than anything else. I do have a good buddy in Paris who I like to visit often (and wish I could see more), and every time I go I learn something new. It wasn’t until a few years ago that I realized how many of my favorite musicians, authors and painters come from France, and that inspired me to start learning the language, so I could form a deeper connection with the art I adore and learn more about the context and history of the people behind it. It’s an interesting connection with Japan as well, as many of the Impressionists were heavily inspired by Japanese compositions and visual style. Learning about France adds another lens, another dimension, through which I can understand the world.',
    },
  },
  {
    id: 'milano',
    name: 'Milano',
    country: 'Italy',
    tag: 'Family roots',
    x: 49,
    y: 30.7,
    side: 'right',
    story: {
      en: 'Italia! I’ve always felt drawn to Italy since childhood, and later discovered that I have Italian heritage. I have a few family members who live here, and I’m fascinated by the Old Masters and the artists of the Italian Renaissance. I’ve been trying to study Italian so I can form a closer connection to the country; it has been on my bucket list probably since shortly after I started learning Japanese. I can only learn so many things at once, but I’ll definitely get around to it some day!',
    },
  },
];

(() => {
  const pins = document.getElementById('pins');
  const cards = document.getElementById('cards');

  // The story's first sentence (or two, when the first is very short), for the cards
  const firstLine = (s) => {
    const [a, b] = s.split(/(?<=[.!])\s/);
    return a.length < 40 && b ? `${a} ${b}` : a;
  };

  // A pin on the map and a card under it for each place
  pins.innerHTML = PLACES.map(
    (p) => `<button type="button" class="pin ${p.side}" data-id="${p.id}"
      style="left:${p.x}%;top:${p.y}%" aria-label="${p.name}, ${p.country}">
      <span class="dot"></span><span class="name">${p.name}</span></button>`,
  ).join('');
  cards.innerHTML = PLACES.map(
    (p, i) => `<article class="place" data-id="${p.id}">
      <button type="button" class="head">
        <span class="n">0${i + 1}</span>
        <span class="tag">${p.tag}</span>
        <h2>${p.name}</h2>
        <span class="country">${p.country}</span>
      </button>
      <p class="first">${firstLine(p.story.en)}</p>
      <p class="story">${p.story.en}</p>
    </article>`,
  ).join('');

  // What on the site comes from a place: tiles of paintings, sketches and books
  const explore = document.getElementById('explore');
  const tile = (href, img, title, kind) =>
    `<a class="work ${kind}" href="${href}"><img src="${img}" alt="" loading="lazy" /><span>${title}</span></a>`;
  const row = (name, tiles) =>
    tiles.length ? `<h3>${name}</h3><div class="row">${tiles.join('')}</div>` : '';
  const showFrom = (place) => {
    const from = place.from || {};
    const paintings = (from.paintings || [])
      .map((id) => (window.PAINTINGS || []).find((p) => p.id === id))
      .filter(Boolean)
      .map((p) =>
        tile(`paintings.html#p=${p.id}`, `assets/img/paintings/${p.image}`, p.title, 'painting'),
      );
    const journal = (from.journal || [])
      .map((id) => (window.JOURNAL || []).find((e) => e.id === id))
      .filter(Boolean)
      .map((e) => tile(window.entryUrl(e), `assets/img/journal/${e.images[0]}`, e.title, 'sketch'));
    const books = (from.books || [])
      .map((id) => (window.BOOKS || []).find((b) => b.img === id))
      .filter(Boolean)
      .map((b) => tile('library.html', `assets/img/library/c-${b.img}.jpg`, b.title, 'book'));
    const any = paintings.length + journal.length + books.length;
    explore.innerHTML =
      `<h2>From ${place.name}</h2>` +
      (any
        ? row('Paintings', paintings) + row('Sketches', journal) + row('Books', books)
        : '<p class="none">Nothing from here on the site yet.</p>');
    explore.hidden = false;
  };

  // Select a place: light up its pin and card, show what comes from there, and have little
  // Dani tell its story
  const select = (id) => {
    const place = PLACES.find((p) => p.id === id);
    document
      .querySelectorAll('[data-id]')
      .forEach((el) => el.classList.toggle('on', el.dataset.id === id));
    const guideOn = window.Guide && window.Guide.on;
    document.body.classList.toggle('reading', !guideOn); // no Dani: the card shows the story
    if (guideOn) window.Guide.say(place.story);
    showFrom(place);
  };
  document.addEventListener('click', (e) => {
    const hit = e.target.closest('.pin, .place .head');
    if (hit) select(hit.closest('[data-id]').dataset.id);
  });
})();
