#include "../include/dataframelib/io.h"
#include "../include/dataframelib/eager_dataframe.h"
#include "../include/dataframelib/lazy_dataframe.h"
#include "../include/dataframelib/dag_node.h"
#include <arrow/io/file.h>
#include <arrow/csv/api.h>
#include <parquet/arrow/reader.h>

namespace dataframelib {
namespace detail {

std::shared_ptr<arrow::Table> read_csv_to_table(const std::string& path) {
    auto in = arrow::io::ReadableFile::Open(path).ValueOrDie();
    auto reader = arrow::csv::TableReader::Make(
        arrow::io::default_io_context(), in,
        arrow::csv::ReadOptions::Defaults(),
        arrow::csv::ParseOptions::Defaults(),
        arrow::csv::ConvertOptions::Defaults()).ValueOrDie();
    return reader->Read().ValueOrDie();
}

std::shared_ptr<arrow::Table> read_parquet_to_table(const std::string& path) {
    auto in = arrow::io::ReadableFile::Open(path).ValueOrDie();
    auto reader = parquet::arrow::OpenFile(in, arrow::default_memory_pool()).ValueOrDie();
    std::shared_ptr<arrow::Table> tbl;
    auto st = reader->ReadTable(&tbl);
    if (!st.ok()) throw std::runtime_error(st.ToString());
    return tbl;
}

} 

EagerDataFrame read_csv(const std::string& p) {
    return EagerDataFrame(detail::read_csv_to_table(p));
}
EagerDataFrame read_parquet(const std::string& p) {
    return EagerDataFrame(detail::read_parquet_to_table(p));
}

LazyDataFrame scan_csv(const std::string& p) {
    auto n = std::make_shared<DagNode>();
    n->id = DagNode::next_id(); n->type = DagNodeType::ScanCSV; n->scan_path = p;
    return LazyDataFrame(n);
}
LazyDataFrame scan_parquet(const std::string& p) {
    auto n = std::make_shared<DagNode>();
    n->id = DagNode::next_id(); n->type = DagNodeType::ScanParquet; n->scan_path = p;
    return LazyDataFrame(n);
}

} 