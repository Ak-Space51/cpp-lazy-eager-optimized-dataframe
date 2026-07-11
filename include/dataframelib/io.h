#pragma once

#include <string>
#include <vector>
#include <arrow/api.h>
#include "eager_dataframe.h"
#include "lazy_dataframe.h"

namespace dataframelib {

EagerDataFrame read_csv(const std::string& path);
EagerDataFrame read_parquet(const std::string& path);
LazyDataFrame scan_csv(const std::string& path);
LazyDataFrame scan_parquet(const std::string& path);

namespace detail {
std::shared_ptr<arrow::Table> read_csv_to_table(const std::string& path);
std::shared_ptr<arrow::Table> read_csv_to_table(const std::string& path,
                                                  const std::vector<std::string>& columns);
std::shared_ptr<arrow::Table> read_parquet_to_table(const std::string& path);
std::shared_ptr<arrow::Table> read_parquet_to_table(const std::string& path,
                                                      const std::vector<std::string>& columns);
void write_table_to_csv(const std::shared_ptr<arrow::Table>& table, const std::string& path);
void write_table_to_parquet(const std::shared_ptr<arrow::Table>& table, const std::string& path);
}

} 