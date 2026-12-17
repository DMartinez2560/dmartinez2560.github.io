/*
 * engineering.js - the Engineering page (engineering.html).
 *
 * 1. Project cards open a pop-out view (lightbox.js) with the card's photo and summary
 *    followed by the matching <template id="project-..."> from the bottom of the page.
 *    engineering.html#project-<name> opens a project directly (old project-page links use this).
 * 2. The section menu (Overview, Projects, Experience, Publications) highlights the
 *    section being read.
 */
{
  const cards = [...document.querySelectorAll('.proj[data-proj]')];

  // Header of the pop-out, built from the card itself, then the project details.
  const render = (i) => {
    const c = cards[i];
    const img = c.querySelector('.pic img');
    const tpl = document.getElementById('project-' + c.dataset.proj);
    return `<div class="lpage">
      <header class="lph">
        <div class="t">
          <p class="kicker m-0">${c.dataset.g}</p>
          <h2>${c.querySelector('h3').innerHTML}</h2>
          <p class="where">${c.querySelector('.where').innerHTML}</p>
          <p class="lead">${c.querySelector('.tx p').innerHTML}</p>
        </div>
        ${img ? `<figure><img src="${img.getAttribute('src')}" alt="${img.alt}"></figure>` : ''}
      </header>
      ${tpl ? tpl.innerHTML : ''}
    </div>`;
  };

  const lb = Lightbox({
    label: 'Project',
    count: () => cards.length,
    render,
    // Keep the address in step with the project shown, so it can be shared.
    onOpen: (i) => history.replaceState(null, '', '#project-' + cards[i].dataset.proj),
    onClose: () => {
      if (location.hash.startsWith('#project-')) history.replaceState(null, '', '#projects');
    },
  });

  for (const [i, c] of cards.entries())
    c.addEventListener('click', (e) => {
      e.preventDefault();
      lb.open(i);
    });

  // engineering.html#project-<name>: scroll to Projects and open that project.
  const fromHash = () => {
    const m = location.hash.match(/^#project-(.+)$/);
    if (!m || lb.isOpen()) return;
    const i = cards.findIndex((c) => c.dataset.proj === m[1]);
    if (i >= 0) {
      document.getElementById('projects').scrollIntoView();
      lb.open(i);
    }
  };
  addEventListener('hashchange', fromHash);
  fromHash();

  // Section menu: highlight the section currently on screen.
  const links = [...document.querySelectorAll('.subnav a[href^="#"]')];
  const sections = links.map((a) => document.querySelector(a.getAttribute('href')));
  const mark = () => {
    let cur = 0;
    sections.forEach((s, i) => {
      if (s && s.getBoundingClientRect().top < 200) cur = i;
    });
    links.forEach((a, i) => a.classList.toggle('on', i === cur));
  };
  addEventListener('scroll', mark, { passive: true });
  mark();
}
