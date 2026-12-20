// Keep the site navigation usable on small screens.
const header = document.querySelector(".home-nav");
const menu = header.querySelector(".home-nav-toggle");
const dropdown = header.querySelector(".home-nav-drop-toggle");
function expand(button, open) {
    button.setAttribute("aria-expanded", String(open));
    button.parentElement.classList.toggle("is-open", open);
}
document.addEventListener("click", event => {
    if (dropdown.contains(event.target)) {
        expand(dropdown, dropdown.getAttribute("aria-expanded") !== "true");
        return;
    }
    expand(dropdown, false);
    expand(menu, menu.contains(event.target) && menu.getAttribute("aria-expanded") !== "true");
});
document.addEventListener("keydown", event => {
    if (event.key !== "Escape") return;
    if (dropdown.getAttribute("aria-expanded") === "true") {
        expand(dropdown, false);
        dropdown.focus();
    } else if (header.classList.contains("is-open")) {
        expand(menu, false);
        menu.focus();
    }
});

// Only play visible examples. Remember a visitor's pause choice across scrolling.
const motion = matchMedia("(prefers-reduced-motion: reduce)");
const videos = document.querySelectorAll(".screen video");
const visible = new Set();
const paused = new Set();
function syncPlayback(video) {
    if (visible.has(video) && !document.hidden && !paused.has(video)) {
        video.play().catch(() => {}); // Autoplay may require a user gesture.
    } else {
        video.pause();
    }
}
const observer = new IntersectionObserver(entries => {
    for (const {target, isIntersecting} of entries) {
        if (isIntersecting) visible.add(target);
        else visible.delete(target);
        syncPlayback(target);
    }
});
for (const video of videos) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "play";
    video.after(button);
    function updateButton() {
        button.setAttribute("aria-label", (video.paused ? "Play" : "Pause") + " preview");
        button.innerHTML = video.paused
            ? '<svg width="16" height="16" viewBox="0 0 16 16" fill="currentColor" aria-hidden="true"><path d="M3 1 15 8 3 15Z"/></svg>'
            : '<svg width="16" height="16" viewBox="0 0 16 16" fill="currentColor" aria-hidden="true"><path d="M3 2h3.5v12H3zM10 2h3.5v12H10z"/></svg>';
    }
    video.addEventListener("play", updateButton);
    video.addEventListener("pause", updateButton);
    button.addEventListener("click", () => {
        if (video.paused) paused.delete(video);
        else paused.add(video);
        syncPlayback(video);
    });
    if (motion.matches) paused.add(video);
    updateButton();
    observer.observe(video);
}
motion.addEventListener("change", () => {
    if (motion.matches) videos.forEach(video => {
        paused.add(video);
        syncPlayback(video);
    });
});

const hero = document.querySelector("#simulations video");
const firstPoster = hero.poster;
const guide = document.querySelector(".film-guide");
const films = document.querySelectorAll("[data-film]");
for (const button of films) {
    button.hidden = false;
    button.addEventListener("click", () => {
        if (button.getAttribute("aria-pressed") === "true") return;
        const film = button.dataset.film;
        films.forEach(item => item.setAttribute("aria-pressed", String(item === button)));
        hero.setAttribute("aria-label", button.textContent + " simulation");
        hero.poster = film === "black-hole" ? firstPoster : "tutorials/images/cards/" + film + ".webp";
        hero.src = new URL(film + ".mp4", hero.src).href;
        guide.href = "tutorials/" + film + ".html";
        guide.firstChild.textContent = button.textContent + " tutorial ";
        syncPlayback(hero);
    });
}

document.addEventListener("visibilitychange", () => videos.forEach(syncPlayback));

const range = document.querySelector(".wipe input");
function compareSurvey() {
    range.parentElement.style.setProperty("--split", range.value + "%");
    range.setAttribute("aria-valuetext", range.value + "% telescope image");
    document.querySelector(".left-tag").hidden = range.value < 25;
    document.querySelector(".right-tag").hidden = range.value > 80;
}
range.addEventListener("input", compareSurvey);
compareSurvey();
