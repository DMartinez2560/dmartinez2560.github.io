# danielenriquemartinez.com

Personal website of Daniel Enrique Martinez: paintings, photography, a journal,
a library, and engineering work. It is a plain static site (HTML, CSS and
JavaScript, no build step), hosted free on GitHub Pages.

## Folder structure

```
index.html            The front door: nine dark full-screen steps. It opens on the landing
                      (#human: the question and the portrait), which holds still until
                      the visitor clicks "Begin exploring" (so the music can start) or
                      goes to the site; then the questions (from Dani's deck), one work
                      each, ending on "Come explore with me" and the red way out.
                      Returning visitors get the way out first. Steps: #human #start
                      #seen #lost #whole #faster #everywhere #choose #explore.
                      A red ↓ (bottom left) skips to Home; the plum ↑ before the name
                      in every page's top bar goes back to the landing (#human).
                      Styles: css/journey.css; scrolling, dots and fades: js/journey.js
index-a.html          The earlier version of the questions (several works per question,
                      clickable full screen), kept so it's easy to switch back; not
                      linked from anywhere
home.html             Home: introduction, About, ways into the site, recent paintings,
                      journal picks, contact (#about, #explore, #contact)
paintings.html        All paintings, filtered by subject and year; a painting opens
                      in a pop-out view (paintings.html#p=<painting-id> opens one directly)
photography.html      Sets (one per category), Highlights, then all photographs with a
                      category filter; a set opens at photography.html#set=<category>.
                      The one dark page (colours set at the end of photography.css)
journal.html          Journal: sketchbook and notebook entries, each opening in a pop-out
                      (journal.html#<entry-id> opens one directly)
blog.html             Chronicles: painting, life drawing and studio posts
                      (blog.html#<entry-id>; the file keeps its old name so links work)
library.html          Library: shelf tiles, subject and language cards, then the shelves
wander.html           Wander: every painting, photo, journal page and Chronicles picture
                      hung on one dark wall, no labels (drawn by js/wander.js)
engineering.html      One scrolling page: overview, projects (each opens in a pop-out
                      view; engineering.html#project-<name>), experience, publications, talks

assets/
  css/main.css        Styles shared by every page (colours are set at the top)
  css/<page>.css      Styles for one page (e.g. journal.css)
  css/utilities.css   Small helper classes (spacing, alignment)
  js/data.js          Paintings and painting series (series not shown for now)
  js/library-data.js  The Library's books (shelf, language, subject, Dani's note)
  js/photos-data.js   Photographs
  js/journal-data.js  Journal entries
  js/app.js           Draws the Paintings page, the painting pop-out and the home page's
                      recent paintings from data.js
  js/library.js       Draws the Library's shelves, its pop-out, the rail and the choices
  js/lightbox.js      The pop-out view shared by Paintings, Home, Photography, Journal,
                      Chronicles, Engineering, Wander and the questions
  js/engineering.js   Engineering page: project pop-outs and the section menu
  js/journey.js       The questions (index.html, index-a.html): the landing's hold and
                      first/returning versions, one step per scroll, dots, fades, and on
                      index-a.html the full-screen view
  js/sound.js         Music and sounds (files in audio/): ambient music in the dark rooms
                      (the questions and Wander), the transition over each slow fade, the
                      button sound, and the speaker button (bottom right) that turns them off
  js/fade.js          The slow fades: into the light from the questions, back to the
                      questions with the ↑, and into Wander (loaded in every page's <head>)
  js/wander.js        Wander page: mixes and sizes the pieces on the wall
  js/photos.js        Draws the Photography page
  js/journal.js       Draws the Journal and Chronicles pages and the home page's journal picks
  img/                Images in folders: paintings/, library/ (book covers c-*.jpg and
                      staged photos s-*.jpg), books/, about/, engineering/, journal/,
                      photography/
  audio/              ambient.mp3, button.mp3, transition.mp3 (used by js/sound.js)
  fonts/              Fonts used by the site
  papers/             PDFs of papers, the patent and the CV

CNAME                 Connects the site to danielenriquemartinez.com (do not delete)
.nojekyll             Tells GitHub Pages to serve the files as they are (do not delete)
```

Pages that show lists of things (paintings, photos, journal, books) read their
content from the data files in `assets/js/`, so adding an item usually means
editing one data file and adding one image. Everything else (the About part of
the home page, Engineering, project details, intro text) is written directly in
the `.html` file.

## Common edits

**Change text on a page.** Open the page's `.html` file, find the text, edit it.

**Add a painting.**
1. Save the image in `assets/img/paintings/` as a `.jpg`, about 1400 px on the long side
   (under about 500 KB). Name it like `p-my-painting.jpg`.
2. In `assets/js/data.js`, copy one line of `PAINTINGS`, paste it, and change
   the values. The fields are explained at the top of that list. The `id`
   must be unique; `paintings.html#p=my-painting` opens it.
3. Series are hidden on the site for now, but you can still record one by
   adding its id to the painting's `series` list, e.g.
   `series: ['moments-worth-the-distance'],`.

**Add a photograph.**
1. Save the image in `assets/img/photography/`, about 1600 px on the long side.
2. In `assets/js/photos-data.js`, copy one entry `{ ... },` and change it.
   `subjects` are its categories; each category is a set on the page and a
   filter button. Add `highlight: true,` to show it under Highlights. Titles
   are kept in the file but not shown on the page for now.
3. To change the order inside a category, edit `CAT_ORDER` near the top of
   `assets/js/photos.js`.

**Add a journal entry.**
1. Save the images in `assets/img/journal/`, named `<id>-1.jpg`, `<id>-2.jpg` ...
2. In `assets/js/journal-data.js`, copy one entry and change it. To link it to
   a painting, put the painting's `id` in `painting`; the post then appears in
   that painting's pop-out view.
3. Its `type` decides the page: 'Sketchbook' and 'Notebooks and ideas' go on the
   Journal, every other type goes on Chronicles (set in `JOURNAL_TYPES` at the end
   of `journal-data.js`).

**Add a book.** Save the cover as `assets/img/library/c-<name>.jpg` (600 px wide) and
the staged photo as `s-<name>.jpg` (1200×800), then add an entry to `BOOKS` in
`assets/js/library-data.js` (its comment lists the fields). To move a book to another
shelf, change its `shelf`.

**Feature a journal entry on the home page.** Add `featured: true,` to the
entry in `assets/js/journal-data.js`.

**Add or change an engineering project.** In `engineering.html`, each project
has a card (in the Projects section) and a `<template id="project-...">` at the
bottom of the page with the details shown when the card is opened (What I did,
images, poster, papers, talks). The card's `data-proj` must match the
template's id without `project-`.

**Change a colour everywhere.** Edit the value in `:root` at the top of
`assets/css/main.css` (for example `--red`).

## Editing the data files

Each entry is one `{ ... },` block with one field per line, e.g.
`title: 'Ammoudi Bay',`. Text goes in quotes; lists go in `[ ]`; every line
ends with a comma. Optional fields can simply be left out. If a page comes up
empty after an edit, a comma or quote is usually missing: press F12 in the
browser, open Console, and it shows the file and line.

Image names are case-sensitive on the live site: `p-Leuven.jpg` and
`p-leuven.jpg` are different files.

## Preview and publish

- **Preview:** open `index.html` in a browser (add `?again` to the address to start the
  questions from the top once you've been through them). Everything works offline.
- **Publish:** commit the changes and push to `main` (in GitHub Desktop:
  write a summary, "Commit to main", then "Push origin"). The live site
  updates within a minute or two.
