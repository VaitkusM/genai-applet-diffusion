#!/bin/sh
# Download the third-party browser libraries into site/vendor/ at pinned versions.
# The files are committed, so this only needs to be run to change a version.
set -eu
KATEX=0.19.4
HLJS=11.13.0
ORT=1.22.0
CDN=https://cdn.jsdelivr.net/npm
cd "$(dirname "$0")/../site/vendor"
get() { mkdir -p "$(dirname "$2")"; curl -fsSL "$1" -o "$2"; echo "  $2"; }

echo "KaTeX $KATEX"
get "$CDN/katex@$KATEX/dist/katex.mjs" katex/katex.mjs
get "$CDN/katex@$KATEX/dist/contrib/auto-render.mjs" katex/contrib/auto-render.mjs
get "$CDN/katex@$KATEX/dist/katex.min.css" katex/katex.min.css
for font in AMS-Regular Caligraphic-Bold Caligraphic-Regular Fraktur-Bold Fraktur-Regular Main-Bold \
    Main-BoldItalic Main-Italic Main-Regular Math-BoldItalic Math-Italic SansSerif-Bold SansSerif-Italic \
    SansSerif-Regular Script-Regular Size1-Regular Size2-Regular Size3-Regular Size4-Regular Typewriter-Regular; do
    get "$CDN/katex@$KATEX/dist/fonts/KaTeX_$font.woff2" "katex/fonts/KaTeX_$font.woff2"
done

echo "highlight.js $HLJS"
get "$CDN/@highlightjs/cdn-assets@$HLJS/es/core.min.js" highlight/core.min.js
get "$CDN/@highlightjs/cdn-assets@$HLJS/es/languages/python.min.js" highlight/python.min.js

echo "ONNX Runtime Web $ORT"
get "$CDN/onnxruntime-web@$ORT/dist/ort.webgpu.min.mjs" ort/ort.webgpu.min.mjs
get "$CDN/onnxruntime-web@$ORT/dist/ort-wasm-simd-threaded.jsep.mjs" ort/ort-wasm-simd-threaded.jsep.mjs
get "$CDN/onnxruntime-web@$ORT/dist/ort-wasm-simd-threaded.jsep.wasm" ort/ort-wasm-simd-threaded.jsep.wasm

cat > VERSIONS.txt <<END
katex $KATEX (MIT)
highlight.js $HLJS (BSD-3-Clause)
onnxruntime-web $ORT (MIT)
END
