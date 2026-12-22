# Third-party notices

This file records the licences of third-party code bundled by
`tools/build-static.mjs`. Model weights and their terms are separate and are
described in `MODEL-LICENSES.md`.

## ONNX Runtime Web 1.23.2

| Field | Value |
| --- | --- |
| Package | `onnxruntime-web` 1.23.2 (with `onnxruntime-common` 1.23.2) |
| Source | <https://github.com/microsoft/onnxruntime> |
| Lockfile | `package-lock.json` records `license: MIT` and the npm integrity `sha512-T09JUtMn+CZLk3mFwqiH0lgQf+4S7+oYHHtk6uhaYAAJI95bTcKi5bOOZYwORXfS/RLZCjDDEXGWIuOCAFlEjg==` |
| Upstream licence | MIT (verified against the upstream `LICENSE` at tag `v1.23.2`) |
| Distribution scope | The `ort*.mjs` and `ort*.wasm` files from the runtime `dist/` directory are copied into the static bundle under `node_modules/onnxruntime-web/dist/`. |

```text
MIT License

Copyright (c) Microsoft Corporation

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

The earlier research records that list ONNX Runtime Web as Apache-2.0 are
superseded by the lockfile entry and this upstream notice; see the dated errata
in `docs/research/README.md`.
