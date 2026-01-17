// scorer/static/scorer/js/touch_drag_patch.js
// 目的：スマホ（特にiOS Safari）で canvas のドラッグがスクロールに奪われる/途中で途切れる問題を改善する
// 方針：
//  - canvas上の標準ジェスチャー（スクロール等）をドラッグ中だけ抑制
//  - ドラッグ中だけ document の touchmove を抑制（常時ブロックしない＝副作用回避）
//  - pointer / touch の両方に対応

(function () {
  function setup(canvas) {
    if (!canvas) return;

    // 念のため（CSS側でも touch-action:none を入れている前提）
    canvas.style.touchAction = "none";

    let dragging = false;

    function preventWhenDragging(e) {
      if (!dragging) return;
      e.preventDefault();
    }

    function start() {
      dragging = true;
      // ドラッグ中だけ document 側でスクロールを止める
      document.addEventListener("touchmove", preventWhenDragging, { passive: false });
    }

    function end() {
      dragging = false;
      document.removeEventListener("touchmove", preventWhenDragging, { passive: false });
    }

    // ---- Touch Events（iOS対策）----
    canvas.addEventListener(
      "touchstart",
      function (e) {
        start();
        // iOSでタッチ開始直後にスクロール判定へ入るのを防ぐ
        e.preventDefault();
      },
      { passive: false }
    );

    canvas.addEventListener("touchend", end, { passive: false });
    canvas.addEventListener("touchcancel", end, { passive: false });

    // ---- Pointer Events（Android/PCも含めた統一）----
    canvas.addEventListener(
      "pointerdown",
      function () {
        start();
      },
      { passive: false }
    );
    canvas.addEventListener("pointerup", end, { passive: false });
    canvas.addEventListener("pointercancel", end, { passive: false });
    canvas.addEventListener("pointerleave", end, { passive: false });
  }

  window.addEventListener("load", function () {
    const canvas = document.getElementById("cv");
    setup(canvas);
  });
})();
