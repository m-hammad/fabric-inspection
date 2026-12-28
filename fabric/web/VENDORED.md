# Copied files

Three libraries run in the browser. They are served from this app instead of a CDN, so the pages
also work without internet and no third party sees who uses them. All come from the official npm
registry (`npm pack`).

| File | Package | Licence | Changed? |
|---|---|---|---|
| `static/htmx.min.js` | `htmx.org@2.0.11` | BSD Zero-Clause | no |
| `phone/litert/index.js` | `@litertjs/core@2.6.0` | Apache 2.0 ([LICENSE](phone/litert/LICENSE)) | yes, see below |
| `phone/litert/wasm/` | `@litertjs/core@2.6.0` | Apache 2.0 | no; only the two variants the page can load |
| `phone/litert/wasm-utils.js` | `@litertjs/wasm-utils@2.6.0` | Apache 2.0 | yes, see below |

LiteRT.js is published by Google. **What was changed:** `index.js` imports `wasm-utils` from the
file next to it, because a browser can't look up npm packages. `wasm-utils.js` was called
`index.js`. Both lost their last line, a pointer to a source map that isn't included, and got a
note at the top that says so.

To compare the copies with the packages:

| Package | SHA-512 |
|---|---|
| `htmx.org-2.0.11.tgz` | `Thx/WtpeOQqSrqBCw/A1cwGJGg4UrVa3+sW0GmrM3p4gJgO89ecH4qtbnyzDDWFvBTqjnIMCgELTNt636dtamA==` |
| `litertjs-core-2.6.0.tgz` | `TH6/5zLq57YzyZH6q+vO8be1SvTH76uDFe+CiL0wWtRNTUDhc2GAWm2YCohhnyt4fPvefSNztg5PKFZGAYL0cw==` |
| `litertjs-wasm-utils-2.6.0.tgz` | `rxARtl8owf+aPV2TsMiAClYDBaEDemML3PjrzBxIpGCvv6POswR7068Kt0sIkrK5XvKkY2Z+JLcm3a9CHmvuUg==` |
