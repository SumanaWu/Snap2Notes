#!/bin/sh
set -eu
cd "$(dirname "$0")"
mkdir -p bin
clang -fobjc-arc -framework Foundation -framework Vision -framework ImageIO -framework CoreGraphics vision_ocr.m -o bin/vision_ocr
printf '%s\n' 'Built local Apple Vision OCR: bin/vision_ocr'
