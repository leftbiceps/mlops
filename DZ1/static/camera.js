"use strict";
const element = id => document.getElementById(id);
const side = 224;
let labelCache;

async function getLabels() {
  if (!labelCache) {
    const response = await fetch("/static/imagenet.txt");
    if (!response.ok) throw new Error("Не удалось загрузить названия классов.");
    labelCache = (await response.text()).trim().split(/\r?\n/);
  }
  return labelCache;
}

function pixelsForModel(photo) {
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = side;
  const ctx = canvas.getContext("2d", {willReadFrequently: true});
  const crop = Math.min(photo.naturalWidth, photo.naturalHeight) * side / 256;
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(photo, (photo.naturalWidth - crop) / 2, (photo.naturalHeight - crop) / 2,
                crop, crop, 0, 0, side, side);
  const rgba = ctx.getImageData(0, 0, side, side).data;
  const rgb = [];
  for (let i = 0; i < rgba.length; i += 4) rgb.push(rgba[i], rgba[i + 1], rgba[i + 2]);
  return rgb;
}

function showResults(scores, labels) {
  const ranked = scores.map((score, id) => ({score, id})).sort((a, b) => b.score - a.score);
  const percent = new Intl.NumberFormat("ru", {style: "percent", maximumFractionDigits: 1});
  element("ranking").replaceChildren(...ranked.slice(0, 3).map(({score, id}) => {
    const row = document.createElement("li");
    const name = document.createElement("span");
    const value = document.createElement("strong");
    const bar = document.createElement("progress");
    name.textContent = labels[id];
    value.textContent = percent.format(score);
    bar.max = 1;
    bar.value = score;
    bar.setAttribute("aria-label", labels[id]);
    row.append(name, value, bar);
    return row;
  }));
  element("results").hidden = false;
}

async function classify(file) {
  const preview = element("preview");
  const url = file ? URL.createObjectURL(file) : "/static/chelsea.png";
  element("controls").disabled = element("demo").disabled = true;
  element("results").hidden = true;
  element("status").textContent = "Распознаю…";
  try {
    const photo = new Image();
    photo.src = url;
    await photo.decode().catch(() => { throw new Error("Не удалось открыть снимок. Попробуй JPEG или PNG."); });
    const data = pixelsForModel(photo);
    preview.src = url;
    await preview.decode();
    preview.alt = file ? "Снимок для распознавания" : "Демонстрационная фотография кошки";
    element("caption").textContent = file ? "Твой снимок" : "Пример снимка";
    const input = {name: "image", shape: [1, side, side, 3], datatype: "UINT8", data};
    const metadata = await fetch("/v2");
    if (!metadata.ok) throw new Error("Сервис пока недоступен.");
    const model = (await metadata.json()).name;
    const response = await fetch(`/v2/models/${encodeURIComponent(model)}/infer`, {
      method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({inputs: [input]})
    });
    if (!response.ok) throw new Error("Сервис не обработал снимок. Попробуй ещё раз.");
    const result = await response.json();
    showResults(result.outputs[0].data, await getLabels());
    element("status").textContent = "Распознавание завершено.";
  } catch (error) {
    element("status").textContent = error instanceof TypeError ? "Нет связи с сервером." : error.message;
  } finally {
    if (file) URL.revokeObjectURL(url);
    element("controls").disabled = element("demo").disabled = false;
  }
}

for (const id of ["camera", "gallery"]) {
  element(id).addEventListener("change", event => {
    const file = event.target.files[0];
    event.target.value = "";
    if (file) classify(file);
  });
}
element("demo").addEventListener("click", () => classify());
