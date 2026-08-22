const CACHE_NAME = "shodo-ai-v2";

const STATIC_FILES = [
  "/static/scorer/logo.jpg",
  "/static/scorer/icon-192.png",
  "/static/scorer/icon-512.png"
];

self.addEventListener("install", function (event) {
  event.waitUntil(
    caches.open(CACHE_NAME).then(function (cache) {
      return cache.addAll(STATIC_FILES);
    })
  );

  // 新しいService Workerをすぐ待機状態から進める
  self.skipWaiting();
});

self.addEventListener("activate", function (event) {
  event.waitUntil(
    caches.keys().then(function (cacheNames) {
      return Promise.all(
        cacheNames
          .filter(function (cacheName) {
            return cacheName !== CACHE_NAME;
          })
          .map(function (cacheName) {
            return caches.delete(cacheName);
          })
      );
    })
  );

  // 開いているPWAにも新しいService Workerを適用する
  self.clients.claim();
});

self.addEventListener("fetch", function (event) {
  const request = event.request;

  // POSTなどはService Workerでは一切処理しない
  // Djangoへ通常どおり直接送る
  if (request.method !== "GET") {
    return;
  }

  const url = new URL(request.url);

  // 外部サイトへのアクセスには介入しない
  if (url.origin !== self.location.origin) {
    return;
  }

  // HTMLページには介入しない
  // CSRFトークンを含むフォームを古いキャッシュから返さないため重要
  if (!url.pathname.startsWith("/static/")) {
    return;
  }

  // staticファイルだけキャッシュを利用する
  event.respondWith(
    caches.match(request).then(function (cachedResponse) {
      if (cachedResponse) {
        return cachedResponse;
      }

      return fetch(request).then(function (networkResponse) {
        if (
          networkResponse &&
          networkResponse.status === 200 &&
          networkResponse.type === "basic"
        ) {
          const responseToCache = networkResponse.clone();

          caches.open(CACHE_NAME).then(function (cache) {
            cache.put(request, responseToCache);
          });
        }

        return networkResponse;
      });
    })
  );
});