# DataFrameLib

A high-performance columnar DataFrame library in C++ built on [Apache Arrow](https://arrow.apache.org/docs/cpp/). Supports eager and lazy execution modes with a rule-based query optimizer.

## Dependencies

| Library | Purpose |
|---------|---------|
| Apache Arrow C++ | Columnar storage, CSV/Parquet I/O |
| Parquet C++ | Parquet file support |
| CMake ≥ 3.16 | Build system |


### Install (Ubuntu/Debian)

```bash
sudo apt update
sudo apt install -y libarrow-dev libparquet-dev 
//Build

mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
cmake --build . -j$(nproc)

```