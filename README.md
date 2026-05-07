# hedeconv

By Arthur Elskens

A GPU-enabled version of the Macenko method for normalizing histology slides.

# Installation

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
cp build/libhedeconv.so ./src/python/hedeconv/
pip install -e .
```