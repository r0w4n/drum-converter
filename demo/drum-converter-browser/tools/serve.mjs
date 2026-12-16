#!/usr/bin/env node
// Dependency-free static file server for the demo. Node's http.server MIME
// table does not reliably map .mjs to a JavaScript type, which breaks ES module
// imports, so the demo ships this tiny server instead.

import { createServer } from "node:http";
import { createReadStream, existsSync, statSync } from "node:fs";
import { extname, join, normalize, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const args = process.argv.slice(2);
const rootArgIndex = args.indexOf("--root");
const root = resolve(
  rootArgIndex >= 0
    ? args[rootArgIndex + 1]
    : process.env.SERVE_ROOT || fileURLToPath(new URL("..", import.meta.url)),
);
const portArg = args.find((arg, index) => !arg.startsWith("--") && args[index - 1] !== "--root");
const port = Number(process.env.PORT || portArg || 8080);

const MIME = {
  ".html": "text/html; charset=utf-8",
  ".js": "text/javascript; charset=utf-8",
  ".mjs": "text/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".wasm": "application/wasm",
  ".onnx": "application/octet-stream",
  ".mid": "audio/midi",
  ".wav": "audio/wav",
  ".mp3": "audio/mpeg",
  ".svg": "image/svg+xml",
  ".map": "application/json; charset=utf-8",
};

createServer((request, response) => {
  const url = new URL(request.url, "http://localhost");
  let pathname = decodeURIComponent(url.pathname);
  if (pathname.endsWith("/")) pathname += "index.html";
  const filePath = normalize(join(root, pathname));
  if (!filePath.startsWith(root)) {
    response.writeHead(403).end("forbidden");
    return;
  }
  if (!existsSync(filePath) || !statSync(filePath).isFile()) {
    response.writeHead(404, { "content-type": "text/plain" }).end("not found");
    return;
  }
  const type = MIME[extname(filePath)] || "application/octet-stream";
  const headers = { "content-type": type };
  if (request.method === "HEAD") {
    response.writeHead(200, headers).end();
    return;
  }
  response.writeHead(200, headers);
  createReadStream(filePath).pipe(response);
}).listen(port, () => {
  console.log(`serving ${root} at http://localhost:${port}/`);
});
