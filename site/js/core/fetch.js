// Downloads that fail loudly, and caches that forget failures.

/** fetch() that throws on HTTP errors (a 404 page is not a model). */
export async function fetchOk(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${new URL(url, location.href).pathname}: HTTP ${response.status}`);
  return response;
}

/**
 * Wrap an async loader so that concurrent and later calls with the same key
 * share one promise, and a failed load is retried on the next call.
 */
export function cached(load) {
  const promises = new Map();
  return (key = '') => {
    if (!promises.has(key)) {
      const promise = load(key);
      promises.set(key, promise);
      promise.catch(() => promises.delete(key));
    }
    return promises.get(key);
  };
}
