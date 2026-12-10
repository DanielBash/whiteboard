const canvas = document.querySelector("canvas");
const context = canvas.getContext("2d");
const statusMessage = document.querySelector("#status-message");
const fullscreenToggle = document.querySelector("#fullscreen-toggle");
const controls = document.querySelector(".slide-controls");
const previous = document.querySelector("#previous-slide");
const next = document.querySelector("#next-slide");
const select = document.querySelector("#slide-select");
const followLive = document.querySelector("#follow-live");
const scenes = new Map();

let slides = [];
let active = null;
let selected = null;
let animation = null;
let connectionStatus = "missing-key";

function setStatus(status) {
    connectionStatus = status;
    updateStatusMessage();
}

function updateStatusMessage() {
    const scene = scenes.get(selected ?? active);
    if (scene?.viewport) {
        statusMessage.hidden = true;
        fullscreenToggle.hidden = !document.fullscreenEnabled;
        return;
    }
    fullscreenToggle.hidden = true;
    statusMessage.hidden = false;
    if (connectionStatus === "unauthorized") {
        statusMessage.textContent = "Неверный ключ доступа";
    } else if (connectionStatus === "missing-key") {
        statusMessage.textContent = "Откройте ссылку из QR-кода на доске";
    } else {
        statusMessage.textContent = "Ожидание трансляции";
    }
}

function scheduleDraw() {
    if (animation === null) {
        animation = requestAnimationFrame(draw);
    }
}

function showSlide(slide) {
    selected = slide;
    const index = slides.indexOf(selected ?? active);
    select.selectedIndex = index;
    previous.disabled = index <= 0;
    next.disabled = index < 0 || index >= slides.length - 1;
    followLive.setAttribute("aria-pressed", String(selected === null));
    updateStatusMessage();
    scheduleDraw();
}

function setCatalog(nextSlides, liveSlide) {
    if (slides.length !== nextSlides.length || slides.some((slide, index) => slide !== nextSlides[index])) {
        slides = nextSlides;
        const available = new Set(slides);
        for (const slide of scenes.keys()) {
            if (!available.has(slide)) scenes.delete(slide);
        }
        select.replaceChildren(...slides.map((slide, index) => new Option(`Слайд ${index + 1} из ${slides.length}`, slide)));
        controls.hidden = slides.length < 2;
    }
    active = liveSlide;
    showSlide(slides.includes(selected) ? selected : null);
}

previous.addEventListener("click", () => {
    if (select.selectedIndex > 0) showSlide(slides[select.selectedIndex - 1]);
});
next.addEventListener("click", () => {
    if (select.selectedIndex >= 0 && select.selectedIndex < slides.length - 1) showSlide(slides[select.selectedIndex + 1]);
});
select.addEventListener("change", () => showSlide(select.value));
followLive.addEventListener("click", () => showSlide(null));

document.addEventListener("keydown", (event) => {
    if (slides.length < 2) return;
    if (event.key === "ArrowLeft" && !previous.disabled) {
        previous.click();
    } else if (event.key === "ArrowRight" && !next.disabled) {
        next.click();
    }
});

fullscreenToggle.addEventListener("click", async () => {
    if (document.fullscreenElement) {
        await document.exitFullscreen();
    } else {
        await document.documentElement.requestFullscreen();
    }
});

document.addEventListener("fullscreenchange", () => {
    fullscreenToggle.setAttribute("aria-pressed", String(Boolean(document.fullscreenElement)));
});

function apply(update) {
    if ("slides" in update) {
        setCatalog(update.slides, update.active);
        return;
    }
    const slide = update.slide;
    if (update.reset) {
        scenes.set(slide, {viewport: null, order: [], groups: new Map(), assets: new Map()});
    }
    const scene = scenes.get(slide);
    if (!scene) return;
    if ("viewport" in update) scene.viewport = update.viewport;
    if ("order" in update) scene.order = update.order;
    const {assets, groups} = scene;

    for (const [key, data] of Object.entries(update.assets ?? {})) {
        assets.delete(key);
        if (data === null) continue;
        const image = new Image();
        assets.set(key, image);
        image.onload = scheduleDraw;
        image.src = "data:image/png;base64," + data;
    }

    for (const [key, commands] of Object.entries(update.groups ?? {})) {
        if (commands === null) {
            groups.delete(key);
        } else {
            groups.set(key, commands.map(compile));
        }
    }
    if (slide === (selected ?? active)) {
        updateStatusMessage();
        scheduleDraw();
    }
}

function compile([kind, geometry, fill, pen, transform, screen, opacity, clips]) {
    let path;
    let rule = "nonzero";
    if (kind === "path") {
        path = new Path2D(geometry[0]);
        rule = geometry[1];
    } else if (kind === "rect") {
        path = new Path2D();
        path.rect(...geometry);
    } else if (kind === "ellipse") {
        path = new Path2D();
        path.ellipse(...geometry, 0, 0, 2 * Math.PI);
    }
    return {path, rule, geometry, fill, pen, transform, screen, opacity, clips};
}

function draw() {
    animation = null;
    const width = Math.max(1, Math.round(canvas.clientWidth * devicePixelRatio));
    const height = Math.max(1, Math.round(canvas.clientHeight * devicePixelRatio));
    if (canvas.width !== width) canvas.width = width;
    if (canvas.height !== height) canvas.height = height;
    context.setTransform(1, 0, 0, 1, 0, 0);
    context.clearRect(0, 0, width, height);
    const scene = scenes.get(selected ?? active);
    if (!scene?.viewport) return;

    const {viewport, order, groups, assets} = scene;
    const [boardWidth, boardHeight, view] = viewport;
    const scale = Math.min(width / boardWidth, height / boardHeight);
    const base = [
        scale, 0, 0, scale, (width - boardWidth * scale) / 2, (height - boardHeight * scale) / 2,
    ];
    context.save();
    context.setTransform(...base);
    context.beginPath();
    context.rect(0, 0, boardWidth, boardHeight);
    context.clip();
    context.fillStyle = "#ffffff";
    context.fillRect(0, 0, boardWidth, boardHeight);

    for (const key of order) {
        for (const primitive of groups.get(key) ?? []) {
            paint(primitive, base, view, scale, assets);
        }
    }
    context.restore();
}

function setTransform(base, view, screen, local) {
    context.setTransform(...base);
    if (!screen && view) context.transform(...view);
    if (local) context.transform(...local);
}

function paint({path, rule, geometry, fill, pen, transform, screen, opacity, clips}, base, view, scale, assets) {
    context.save();
    for (const [rect, clipTransform, clipScreen] of clips) {
        setTransform(base, view, clipScreen, clipTransform);
        context.beginPath();
        context.rect(...rect);
        context.clip();
    }
    setTransform(base, view, screen, transform);
    context.globalAlpha = opacity;

    if (!path) {
        const image = assets.get(geometry[0]);
        if (image?.complete && image.naturalWidth) context.drawImage(image, ...geometry[1]);
    } else {
        if (fill) {
            context.fillStyle = fill;
            context.fill(path, rule);
        }
        if (pen) {
            const [color, width, cosmetic, cap, join, miter, dashes, offset] = pen;
            const matrix = context.getTransform();
            const zoom = Math.sqrt(Math.abs(matrix.a * matrix.d - matrix.b * matrix.c)) / scale;
            const lineWidth = cosmetic && zoom > 0 ? width / zoom : width;
            context.strokeStyle = color;
            context.lineWidth = lineWidth;
            context.lineCap = cap;
            context.lineJoin = join;
            context.miterLimit = miter;
            context.setLineDash(dashes.map(dash => dash * lineWidth));
            context.lineDashOffset = -offset * lineWidth;
            context.stroke(path);
        }
    }
    context.restore();
}

let retry = 500;

function connect(key) {
    setStatus("waiting");
    const url = new URL("ws/view", document.baseURI);
    url.protocol = location.protocol === "https:" ? "wss:" : "ws:";
    url.searchParams.set("slides", "1");
    const socket = new WebSocket(url);
    socket.onopen = () => socket.send(key);
    socket.onmessage = ({data}) => {
        apply(JSON.parse(data));
        retry = 500;
    };
    socket.onclose = ({code}) => {
        setCatalog([], null);
        if (code === 1008) {
            setStatus("unauthorized");
            return;
        }
        setStatus("waiting");
        setTimeout(() => connect(key), retry);
        retry = Math.min(8000, retry * 2);
    };
}

new ResizeObserver(scheduleDraw).observe(canvas);
if (location.hash.length > 1) {
    connect(decodeURIComponent(location.hash.slice(1)));
} else {
    setStatus("missing-key");
}
