Vendored, unmodified:
- barcode-detector 3.2.5 (npm), dist/es/{index,ponyfill,zxing-exported}.js, MIT (LICENSE)
- zxing-wasm 3.1.8 (npm), dist/reader/zxing_reader.wasm, (LICENSE-zxing-wasm)
The library defaults to loading the .wasm from a CDN; scan.js overrides that
with setZXingModuleOverrides so everything is served from this site.
