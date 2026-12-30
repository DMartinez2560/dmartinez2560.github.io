/*
 * guides.js - the "Choose your guide" CONCEPT page (guides.html).
 *
 * GUIDES is the list of little Danis to choose from. Each has a sprite sheet in
 * experiments/assets/img/guide/ (three frames side by side: eyes open, blinking, talking), a
 * name, what you'd see with him, and what he says when chosen. For now choosing one only
 * makes him talk;
 * later it would reshape the site's layout and navigation around his side of the work.
 */
const GUIDES = [
  {
    id: 'skater',
    name: 'The Skater',
    sees: 'Street life, sketches on the go, and the cities I call home.',
    says: "Grab a board! I'll show you the sketches I make on trains, in cafés and on the street.",
  },
  {
    id: 'guitarist',
    name: 'The Guitarist',
    sees: 'Music, nightlife paintings, Ransack Reality and the songs behind the work.',
    says: "Let's go out tonight. Jazz nights, live shows, and paintings made to a soundtrack.",
  },
  {
    id: 'painter',
    name: 'The Painter',
    sees: 'Paintings, plein air trips, life drawing and the Old Masters.',
    says: 'Bring your brush. From Parc Caillebotte to the Atlanta Artists Center, this way.',
  },
  {
    id: 'engineer',
    name: 'The Engineer',
    sees: 'Robots, notebooks, the PhD, and how things are built.',
    says: 'Right this way. Blueprints, robots and a few equations, explained over coffee.',
  },
];

(() => {
  const list = document.getElementById('guides');
  const said = document.getElementById('said');
  list.innerHTML = GUIDES.map(
    (g) => `<button type="button" class="pick" data-id="${g.id}">
      <span class="sprite" style="background-image:url(experiments/assets/img/guide/dani-${g.id}.png)"></span>
      <strong>${g.name}</strong>
      <span class="sees">${g.sees}</span>
    </button>`,
  ).join('');

  // Each little Dani blinks now and then, on his own timer
  const sprites = [...list.querySelectorAll('.sprite')];
  setInterval(() => {
    const s = sprites[Math.floor(Math.random() * sprites.length)];
    if (s.dataset.f) return;
    s.dataset.f = '1';
    setTimeout(() => delete s.dataset.f, 160);
  }, 900);

  // Choosing one: he talks (for now)
  list.addEventListener('click', (e) => {
    const pick = e.target.closest('.pick');
    if (!pick) return;
    const guide = GUIDES.find((g) => g.id === pick.dataset.id);
    list.querySelectorAll('.pick').forEach((p) => p.classList.toggle('on', p === pick));
    const sprite = pick.querySelector('.sprite');
    sprite.dataset.f = '2';
    setTimeout(() => delete sprite.dataset.f, 1200);
    said.textContent = `${guide.name}: “${guide.says}”`;
  });
})();
