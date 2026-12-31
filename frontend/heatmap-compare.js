/*
 * PulmoScan heatmap comparison slider (standalone module).
 *
 * Shows the original chest X-ray and the Grad-CAM overlay in the
 * same frame. A slider reveals more or less of the overlay, so the
 * highlighted region can be compared with the original image.
 *
 * This module is not wired into index.html yet. It only defines
 * window.PulmoScanHeatmapCompare with a create() helper:
 *
 *   var compare = window.PulmoScanHeatmapCompare.create(container, {
 *     originalSrc: originalDataUrl,
 *     overlaySrc: overlayDataUrl
 *   });
 *   compare.setOriginal(newOriginalDataUrl);
 *   compare.setOverlay(newOverlayDataUrl);
 *   compare.setPosition(50); // 0-100, percent of overlay shown
 *   compare.destroy();
 *
 * Learning only, not a diagnosis. The slider only changes how much
 * of the overlay is visible; it does not change the prediction.
 */
(function () {
  "use strict";

  var STYLE_ID = "pulmoscan-heatmap-compare-style";

  var CSS = [
    ".hc-wrap{position:relative;width:100%;max-width:640px;margin:0 auto;",
    "background:#0f172a;border-radius:12px;overflow:hidden;}",
    ".hc-base{display:block;width:100%;height:auto;}",
    ".hc-overlay{position:absolute;inset:0;width:100%;height:100%;",
    "object-fit:cover;pointer-events:none;}",
    ".hc-divider{position:absolute;top:0;bottom:0;width:2px;",
    "background:#f8fafc;box-shadow:0 0 0 1px rgba(15,23,42,.45);",
    "transform:translateX(-1px);pointer-events:none;}",
    ".hc-label{position:absolute;top:10px;padding:2px 8px;",
    "border-radius:999px;background:rgba(15,23,42,.72);color:#f8fafc;",
    "font:600 12px/1.5 system-ui,sans-serif;pointer-events:none;}",
    ".hc-label-left{left:10px;}",
    ".hc-label-right{right:10px;}",
    ".hc-range{display:block;width:100%;margin:10px 0 2px;",
    "accent-color:#38bdf8;cursor:pointer;}",
    ".hc-caption{margin:4px 0 0;text-align:center;color:#64748b;",
    "font:400 12px/1.5 system-ui,sans-serif;}"
  ].join("");

  function ensureStyle() {
    if (document.getElementById(STYLE_ID)) {
      return;
    }
    var style = document.createElement("style");
    style.id = STYLE_ID;
    style.textContent = CSS;
    document.head.appendChild(style);
  }

  function clampPosition(value) {
    var number = Number(value);
    if (isNaN(number)) {
      return 50;
    }
    return Math.min(100, Math.max(0, number));
  }

  function makeImage(className, alt) {
    var img = document.createElement("img");
    img.className = className;
    img.alt = alt;
    return img;
  }

  function makeLabel(text, sideClass) {
    var label = document.createElement("span");
    label.className = "hc-label " + sideClass;
    label.textContent = text;
    return label;
  }

  function create(container, options) {
    if (!container) {
      throw new Error("HeatmapCompare.create needs a container element.");
    }
    options = options || {};
    ensureStyle();

    var wrap = document.createElement("div");
    wrap.className = "hc-wrap";

    var base = makeImage("hc-base", options.originalAlt || "Original chest X-ray");
    var overlay = makeImage("hc-overlay", options.overlayAlt || "Grad-CAM overlay");
    var divider = document.createElement("div");
    divider.className = "hc-divider";
    divider.setAttribute("aria-hidden", "true");

    wrap.appendChild(base);
    wrap.appendChild(overlay);
    wrap.appendChild(divider);
    wrap.appendChild(makeLabel(options.originalLabel || "Original", "hc-label-left"));
    wrap.appendChild(makeLabel(options.overlayLabel || "Grad-CAM", "hc-label-right"));

    var range = document.createElement("input");
    range.type = "range";
    range.className = "hc-range";
    range.min = "0";
    range.max = "100";
    range.step = "1";
    range.setAttribute(
      "aria-label",
      "Comparison slider: how much of the Grad-CAM overlay is shown"
    );

    var caption = document.createElement("p");
    caption.className = "hc-caption";
    caption.textContent =
      options.caption ||
      "Move the slider to compare the original X-ray with the Grad-CAM overlay.";

    container.appendChild(wrap);
    container.appendChild(range);
    container.appendChild(caption);

    function setPosition(value) {
      var position = clampPosition(value);
      range.value = String(position);
      overlay.style.clipPath =
        "inset(0 " + (100 - position) + "% 0 0)";
      divider.style.left = position + "%";
      return position;
    }

    function onInput() {
      setPosition(range.value);
    }
    range.addEventListener("input", onInput);

    function setOriginal(src) {
      if (src) {
        base.src = src;
      }
    }

    function setOverlay(src) {
      if (src) {
        overlay.src = src;
      }
    }

    function destroy() {
      range.removeEventListener("input", onInput);
      [wrap, range, caption].forEach(function (node) {
        if (node.parentNode) {
          node.parentNode.removeChild(node);
        }
      });
    }

    setOriginal(options.originalSrc);
    setOverlay(options.overlaySrc);
    setPosition(
      options.position === undefined ? 50 : options.position
    );

    return {
      setOriginal: setOriginal,
      setOverlay: setOverlay,
      setPosition: setPosition,
      destroy: destroy,
      elements: { wrap: wrap, base: base, overlay: overlay, range: range }
    };
  }

  window.PulmoScanHeatmapCompare = { create: create };
})();
