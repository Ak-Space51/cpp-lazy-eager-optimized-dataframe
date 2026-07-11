#pragma once
#include <arrow/api.h>
#include <memory>
#include <string>
#include <vector>
#include "expression.h"
#include "dag_node.h"

namespace dataframelib {
class EagerDataFrame {
public:
    EagerDataFrame() = default;
    explicit EagerDataFrame(std::shared_ptr<arrow::Table> table);

    static EagerDataFrame from_columns(
        const std::vector<std::pair<std::string, std::shared_ptr<arrow::Array>>>& cols);

    void write_csv(const std::string& path) const;
    void write_parquet(const std::string& path) const;

    EagerDataFrame select(const std::vector<std::string>& columns) const;
    EagerDataFrame filter(const ExprPtr& predicate) const;
    EagerDataFrame with_column(const std::string& name, const ExprPtr& expr) const;
    EagerDataFrame group_by(const std::vector<std::string>& keys) const;
    EagerDataFrame aggregate(
        const std::vector<std::pair<std::string, ExprPtr>>& agg_exprs) const;
    EagerDataFrame aggregate(
        const std::vector<std::pair<std::string, std::string>>& agg_map) const;
    EagerDataFrame join(const EagerDataFrame& other,
                        const std::vector<std::string>& on,
                        const std::string& how = "inner") const;
    EagerDataFrame sort(const std::vector<std::string>& columns, bool ascending = true) const;
    EagerDataFrame head(int64_t n) const;

    std::shared_ptr<arrow::Table> table() const { return table_; }
    int64_t num_rows() const { return table_ ? table_->num_rows() : 0; }
    int num_columns() const { return table_ ? table_->num_columns() : 0; }

private:
    std::shared_ptr<arrow::Table> table_;
    std::vector<std::string> group_keys_;
    std::shared_ptr<arrow::ChunkedArray> eval_expr(const ExprPtr& expr) const;
};


inline EagerDataFrame from_columns(
        const std::vector<std::pair<std::string, std::shared_ptr<arrow::Array>>>& cols) {
    return EagerDataFrame::from_columns(cols);
}

} 