#!/bin/sh
# Builds ALGENCAN 3.1.1 (TANGO project, GPL) as a shared library, from its authors' unmodified sources.
# The sources are not part of this repository. Usage: sh build_algencan.sh DIR ; export ALGENCAN_LIB=DIR/libalgencan.so
set -e
mkdir -p "$1"; cd "$1"
curl -sSL -o algencan.tgz https://www.ime.usp.br/~egbirgin/tango/sources/algencan-3.1.1.tgz
echo "ab2a5496e9da49c508f68809cc339f9a604407329be24e3299bd7c21f14d6188  algencan.tgz" | sha256sum -c -
tar xzf algencan.tgz
cd algencan-3.1.1
make CC=gcc CP=g++ FC=gfortran FFLAGS="-O3 -fPIC -fallow-argument-mismatch -w" > ../make.log 2>&1  # not parallel
gfortran -shared -o ../libalgencan.so -Wl,--whole-archive lib/libalgencan.a -Wl,--no-whole-archive
